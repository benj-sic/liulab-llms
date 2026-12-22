"""The gateway's server: answers each call from the cache or a provider, under its meter's ceiling."""

import dataclasses
import itertools
import logging
import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast

from labllm import peak, wire
from labllm.ceiling import Ceilings, largest_cost
from labllm.clock import Clock, SystemClock
from labllm.errors import (
    GatewayUnreachable,
    PeakHours,
    ProviderUnavailable,
    Rejected,
    Stopped,
)
from labllm.flights import Flights
from labllm.retry import BUDGET_S, Retries, unreadable
from labllm.server.limits import Gate, Pause, RateLimit, estimate_input_tokens
from labllm.server.prices import Prices
from labllm.server.record import Record, Row

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Attempt:
    """What one attempt at a provider returned.

    `output` is the reply text for chat, or Jev's answers; `usage` is the provider's usage as
    received; `response` is the provider's whole response, kept in the record. `input_tokens`
    is the input the provider counted, if known; it corrects the rate limit's estimate.
    `tool_calls` are the tools the model asked for, as `labllm.wire` carries them: None for a
    form without tools, empty for a final answer. An empty `output` with no tool calls is a
    failed attempt, paid for and tried again.
    """

    output: Any
    usage: dict[str, Any]
    cost_usd: float
    response: Any = None
    input_tokens: int | None = None
    tool_calls: list[dict[str, Any]] | None = None


def retry_after_s(headers: Mapping[str, str] | None) -> float | None:
    """Return the wait a provider's response headers ask for, in seconds, or None.

    Reads ``retry-after-ms``, then ``Retry-After`` in seconds or as an HTTP date.
    """
    if headers is None:
        return None
    for name, scale in (("retry-after-ms", 1e-3), ("retry-after", 1.0)):
        raw = headers.get(name)
        if raw is None:
            continue
        try:
            wait = float(raw) * scale
        except ValueError:
            try:
                wait = parsedate_to_datetime(raw).timestamp() - time.time()
            except (TypeError, ValueError):
                continue
        if math.isfinite(wait):
            return max(wait, 0.0)
    return None


#: Sends one request form to a provider, once. It raises `ProviderUnavailable` for a failure
#: worth another attempt, with the provider's overload shape; another `Stopped` subclass or
#: `Rejected` for one the caller must see at once; the error's `cost_usd` is what the attempt
#: paid before it failed. The seam where tests play the provider.
#: A provider that sends more input than its form holds has an `as_sent(form)` method, which
#: returns the form as it is sent; the call's reservation counts that one.
#: A provider that sends some forms to an address the form does not name has a
#: `destination(form)` method; that address joins the call's cache key.
Provider = Callable[[dict[str, Any]], Attempt]


class Server:
    """The lab gateway, minus its HTTP: one per process, safe from many threads.

    Parameters
    ----------
    record
        Every exchange goes in it, and the cache is read from it.
    prices
        Prices each call before it is sent.
    providers
        The provider for each route it serves, `"chat"` or `"jev"`.
    clock
        Times each exchange, decides peak hours, and runs every wait.
    peak_margin_s
        New off-peak-only calls stop this many seconds before peak starts.
    limits
        Rate limits by provider, such as ``"deepseek"``, or by one model, such as
        ``"openai/gpt-5.5"``. A model's own limits replace its provider's.
    retry_budget_s
        How long a call keeps trying an unavailable provider after its first failure.
    """

    def __init__(
        self,
        record: Record,
        prices: Prices,
        providers: Mapping[str, Provider],
        *,
        clock: Clock | None = None,
        peak_margin_s: float = peak.MARGIN_S,
        limits: Mapping[str, RateLimit] | None = None,
        retry_budget_s: float = BUDGET_S,
    ) -> None:
        self._record = record
        self._prices = prices
        self._providers = dict(providers)
        self._clock = clock or SystemClock()
        self._peak_margin_s = peak_margin_s
        self._limits = dict(limits or {})
        self._retry_budget_s = retry_budget_s
        self._lock = threading.Lock()
        self._ceilings = Ceilings(record.spent)
        self._gates: dict[str, Gate] = {}
        self._pauses: dict[str, Pause] = {}
        self._arrivals = itertools.count()
        self._flights = Flights(self._clock)

    def answer(self, path: str, body: bytes) -> tuple[int, bytes]:
        """Answer one HTTP post with a status and body, as `labllm.wire` encodes them."""
        try:
            call = wire.Call.decode(body)
            _check(call.form)
            if wire.PATHS[call.form["route"]] != path:
                raise Rejected(f"{path} does not take a {call.form['route']} call")
            return wire.encode_reply(self._answer(call))
        except (Stopped, Rejected, PeakHours) as e:
            return wire.encode_error(e)
        except Exception as e:
            log.exception("the gateway failed on a call to %s", path)
            return wire.encode_error(GatewayUnreachable(f"the gateway failed: {e!r}"))

    def http(self, host: str, port: int) -> ThreadingHTTPServer:
        """Return an HTTP server for this gateway at `host` and `port`, not yet serving."""
        httpd = _HTTPServer((host, port), _Handler)
        httpd.gateway = self
        return httpd

    def _answer(self, call: wire.Call) -> dict[str, Any]:
        form = call.form
        provider = self._providers.get(form["route"])
        destination = getattr(provider, "destination", None)
        where = destination(form) if destination else None
        key = wire.cache_key(form if where is None else {**form, "destination": where})
        started = self._clock.now()
        hit = self._hit(call, key, started)
        if hit is not None:
            return hit
        if provider is None:
            raise Rejected(f"this gateway does not serve {form['route']} calls yet")
        with self._flights.claim(key):
            hit = self._hit(call, key, started)
            if hit is not None:
                return hit
            return self._attempts(call, key, started, provider)

    def _hit(self, call: wire.Call, key: str, started: float) -> dict[str, Any] | None:
        entry = self._record.entry(key)
        if entry is None:
            return None
        self._record.add(Row(call, key, started, self._clock.now(), cached=True))
        route = call.form["route"]
        return wire.reply(
            route,
            entry.reply[wire.output_field(route)],
            entry.usage,
            cost_usd=0.0,
            first_cost_usd=entry.cost_usd,
            cached=True,
            attempts=0,
            tool_calls=entry.reply.get("tool_calls"),
        )

    def _attempts(
        self, call: wire.Call, key: str, started: float, provider: Provider
    ) -> dict[str, Any]:
        form = call.form
        as_sent = getattr(provider, "as_sent", None)
        reserve = largest_cost(self._prices.price(form), as_sent(form) if as_sent else form)
        gate, pause = self._gate(form)
        tokens = estimate_input_tokens(form)
        arrival = next(self._arrivals)
        retries = Retries(self._clock, self._retry_budget_s)
        paid = 0.0
        try:
            while True:
                turn = gate.wait(arrival, tokens)
                try:
                    if call.off_peak_only:
                        off_peak = self._prices.price(form).off_peak
                        peak.check(off_peak, self._clock.now(), self._peak_margin_s)
                    self._ceilings.hold(call, reserve)
                except BaseException:
                    turn.cancel()
                    raise
                retries.attempts += 1
                sent = self._clock.now()
                done = Row(
                    call,
                    key,
                    sent,
                    None,
                    attempt=retries.attempts,
                    waited_s=sent - started,
                    reserved_usd=reserve,
                )
                input_tokens = None
                try:
                    row_id = self._record.add(done)
                except BaseException:
                    self._ceilings.settle(call.meter, reserve, 0.0)
                    turn.cancel()
                    raise
                try:
                    attempt = provider(form)
                    input_tokens = attempt.input_tokens
                except Exception as e:
                    failure = unreadable(e, form["provider"])
                    # Nonzero when the attempt paid before failing, as for a file's parsing.
                    paid += failure.cost_usd
                    self._ceilings.settle(call.meter, reserve, failure.cost_usd)
                    self._record.finish(
                        row_id,
                        self._ended(
                            done,
                            error=failure.reason,
                            message=str(failure),
                            cost_usd=failure.cost_usd,
                        ),
                    )
                    if not isinstance(failure, ProviderUnavailable):
                        raise
                    # Overload or no answer at all: every caller of this provider waits it out.
                    pause.extend(until := retries.next_try(failure))
                    log.info(
                        "pausing %s until %.1f s from now: %s",
                        form["provider"],
                        until - sent,
                        failure,
                    )
                    again = retries.again(failure)
                else:
                    self._ceilings.settle(call.meter, reserve, attempt.cost_usd)
                    reply = wire.recorded_reply(form["route"], attempt.output, attempt.tool_calls)
                    if attempt.output or attempt.tool_calls:
                        self._record.finish(
                            row_id,
                            self._ended(
                                done,
                                reply=reply,
                                usage=attempt.usage,
                                response=attempt.response,
                                cost_usd=attempt.cost_usd,
                            ),
                        )
                        return wire.reply(
                            form["route"],
                            attempt.output,
                            attempt.usage,
                            cost_usd=paid + attempt.cost_usd,
                            first_cost_usd=attempt.cost_usd,
                            cached=False,
                            attempts=retries.attempts,
                            tool_calls=attempt.tool_calls,
                        )
                    paid += attempt.cost_usd
                    empty = ProviderUnavailable(
                        f"{form['provider']} sent an empty reply", status=200
                    )
                    self._record.finish(
                        row_id,
                        self._ended(
                            done,
                            error=empty.reason,
                            message=str(empty),
                            usage=attempt.usage,
                            response=attempt.response,
                            cost_usd=attempt.cost_usd,
                        ),
                    )
                    again = retries.again(empty)
                finally:
                    turn.done(input_tokens)
                started = self._clock.now()
                self._clock.sleep_until(again)
        except (Stopped, Rejected, PeakHours) as e:
            e.cost_usd, e.attempts = paid, retries.attempts
            raise

    def _ended(self, row: Row, **fields: Any) -> Row:
        return dataclasses.replace(row, finished_at=self._clock.now(), **fields)

    def _gate(self, form: dict[str, Any]) -> tuple[Gate, Pause]:
        provider = form["provider"]
        name = f"{provider}/{form['model']}"
        if name not in self._limits:
            name = provider
        with self._lock:
            pause = self._pauses.setdefault(provider, Pause())
            gate = self._gates.get(name)
            if gate is None:
                limit = self._limits.get(name, RateLimit())
                gate = self._gates[name] = Gate(limit, pause, self._clock)
            return gate, pause


def _check(form: dict[str, Any]) -> None:
    settings = form.get("settings")
    if (
        not isinstance(form.get("provider"), str)
        or not isinstance(form.get("model"), str)
        or not isinstance(settings, dict)
        or not isinstance(settings.get("max_output_tokens"), int)
    ):
        raise Rejected("not a call: its form lacks a provider, a model or an output limit")


class _HTTPServer(ThreadingHTTPServer):
    gateway: Server


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        status, out = cast(_HTTPServer, self.server).gateway.answer(self.path, body)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, format: str, *args: Any) -> None:
        log.info("%s %s", self.address_string(), format % args)
