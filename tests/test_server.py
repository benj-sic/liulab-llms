"""The gateway server through its HTTP route, beyond what the shared call-layer suite covers."""

import base64
import copy
import dataclasses
import functools
import hashlib
import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import httpx2
import openai
import psycopg
import pytest
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.types.utils import ChatCompletionMessageToolCall, Function

from gateway_harness import read_record, running, stand_in
from harness import CHAT, HOUR, MONDAY, PEAK, PRICES, blank_pdf
from labllm import (
    CeilingReached,
    ChatReply,
    Gateway,
    GatewayUnreachable,
    JevReply,
    Model,
    ProviderExhausted,
    ProviderUnavailable,
    Rejected,
    files,
    wire,
)
from labllm.client import HttpTransport
from labllm.peak import MARGIN_S
from labllm.retry import BUDGET_S
from labllm.server import Attempt, Prices, Provider, Record, Server
from labllm.server.__main__ import main
from labllm.server.chat import LiteLLMChat, request
from labllm.server.decisions import ByProvider, OpenAIDecisions
from labllm.server.jev import TypeSafeJev
from labllm.server.limits import RateLimit
from labllm.server.prices import litellm
from labllm.server.settings import load
from labllm.testing import FakeClock, FakeGateway, Price

DEEPSEEK = "deepseek-v4-flash"
SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}


@contextmanager
def gateway(
    conninfo: str,
    providers: Mapping[str, Provider],
    prices: Mapping[str, Price] = PRICES,
    clock: FakeClock | None = None,
    **settings: Any,
) -> Iterator[Gateway]:
    """A client of a fresh gateway on a fake clock; `settings` go to `Server`."""
    clock = clock or FakeClock()
    with Record(conninfo) as record:
        server = Server(record, Prices(prices), providers, clock=clock, **settings)
        with running(server) as url:
            yield Gateway(repo="tests", person="ann", transport=HttpTransport(url), clock=clock)


def send(
    conninfo: str, provider: Provider, model: Model, *, schema: dict[str, Any] | None = None
) -> ChatReply:
    """Send one chat call through a fresh gateway whose chat provider is `provider`."""
    with gateway(conninfo, {"chat": provider}) as gw, gw.meter("one", ceiling_usd=1.0) as m:
        return m.chat(model, user="answer in json", schema=schema)


class Completion:
    """Plays `litellm.completion`: keeps what it was sent and answers with LiteLLM's own mock.

    Sent tools, it answers by calling the function `calls` names in turn, with its text as the
    arguments.
    """

    def __init__(
        self,
        text: str | list[str] = '{"n": 1}',
        error: Exception | None = None,
        calls: list[str] | None = None,
    ) -> None:
        self.texts = [text] if isinstance(text, str) else text
        self.error = error
        self.calls = calls or ["answer"]
        self.sent: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.sent.append(kwargs)
        if self.error is not None:
            raise self.error
        text = self.texts[min(len(self.sent), len(self.texts)) - 1]
        # LiteLLM takes an empty mock for no mock at all, so an empty reply is emptied after.
        response = litellm().completion(
            model=kwargs["model"], messages=kwargs["messages"], mock_response=text or "-"
        )
        response.choices[0].message.content = text
        if kwargs.get("tools"):
            name = self.calls[min(len(self.sent), len(self.calls)) - 1]
            response.choices[0].message.content = None
            response.choices[0].message.tool_calls = [
                ChatCompletionMessageToolCall(
                    function=Function(name=name, arguments=text), id=f"call_{len(self.sent)}"
                )
            ]
        return response


def test_every_attempt_is_kept_whole_with_its_labels(conninfo: str) -> None:
    provider = stand_in(lambda form: "abc", PRICES)
    with gateway(conninfo, {"chat": provider}) as gw, gw.meter("pass", ceiling_usd=1.0) as m:
        m.chat(CHAT, system="be brief", user="hello", tag="GSE1")
    with psycopg.connect(conninfo) as conn:
        row = conn.execute(
            "SELECT form, reply, usage, cost_usd, person, repo, meter, label, tag FROM exchanges"
        ).fetchone()
    assert row is not None
    form, reply, usage, cost, *labels = row
    assert form["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hello"},
    ]
    assert (reply, usage, cost) == (
        {"text": "abc"},
        {"input_tokens": 13, "output_tokens": 3},
        pytest.approx(0.03),
    )
    assert labels == ["ann", "tests", m.id, "pass", "GSE1"]


def test_a_retired_entry_stays_in_the_record_and_the_next_call_pays(conninfo: str) -> None:
    provider = stand_in(lambda form: "abc", PRICES)
    with gateway(conninfo, {"chat": provider}) as gw, gw.meter("retire", ceiling_usd=1.0) as m:
        m.chat(CHAT, user="hello")
        key = read_record(conninfo)[0].key
        # How an admin retires an entry by hand.
        with psycopg.connect(conninfo) as conn:
            conn.execute(
                "UPDATE exchanges SET retired_at = now() WHERE key = %s AND retired_at IS NULL",
                (key,),
            )
        again = m.chat(CHAT, user="hello")
        third = m.chat(CHAT, user="hello")
    assert (again.cached, third.cached) == (False, True)
    assert [(e.key, e.cached) for e in read_record(conninfo)] == [
        (key, False),
        (key, False),
        (key, True),
    ]


def test_a_restart_keeps_each_meters_spend(conninfo: str) -> None:
    provider = stand_in(lambda form: "abc", PRICES)
    with (
        Record(conninfo) as record,
        running(Server(record, Prices(PRICES), {"chat": provider})) as url,
    ):
        gw = Gateway(repo="tests", transport=HttpTransport(url), clock=FakeClock())
        m = gw.meter("long pass", ceiling_usd=0.12)
        m.chat(CHAT, user="one")  # spends 0.03
    port = int(url.rsplit(":", 1)[1])
    with (
        Record(conninfo) as record,
        running(Server(record, Prices(PRICES), {"chat": provider}), port),
        pytest.raises(CeilingReached),
    ):
        m.chat(CHAT, user="two")  # 0.03 spent before the restart, plus 0.10 held


def test_an_attempt_in_flight_through_a_crash_still_holds_its_reservation(conninfo: str) -> None:
    started, release = threading.Event(), threading.Event()

    def slow(form: dict[str, Any]) -> str:
        started.set()
        assert release.wait(timeout=10)
        return "abc"

    def call(user: str) -> bytes:
        form = wire.chat_form(CHAT, user=user, system=None, schema=None)
        meter = {"meter": "m1", "label": "crash", "ceiling_usd": 0.15, "off_peak_only": False}
        return wire.Call(form=form, person="ann", repo="tests", tag=None, **meter).encode()

    clock = FakeClock()
    with Record(conninfo) as record, ThreadPoolExecutor(1) as pool:
        crashing = Server(record, Prices(PRICES), {"chat": stand_in(slow, PRICES)}, clock=clock)
        in_flight = pool.submit(crashing.answer, "/chat", call("one"))
        try:
            assert started.wait(timeout=10)
            # A gateway started over the same record while that attempt is in flight, as after
            # a crash, counts it at its reservation: 0.10 held, and 0.10 more would cross.
            answers = {"chat": stand_in(lambda f: "abc", PRICES)}
            restarted = Server(record, Prices(PRICES), answers, clock=clock)
            with pytest.raises(CeilingReached):
                wire.decode_response(*restarted.answer("/chat", call("two")))
        finally:
            release.set()
        wire.decode_response(*in_flight.result(timeout=10))
    assert [(e.form is not None, e.cost_usd) for e in read_record(conninfo)] == [
        (True, pytest.approx(0.03))
    ]


class BrokenRecord(Record):
    """A record whose database fails on every read of the cache."""

    def entry(self, key: str) -> Any:
        raise psycopg.OperationalError("the database went away")


def test_a_failure_inside_the_gateway_is_gateway_unreachable(conninfo: str) -> None:
    provider = stand_in(lambda form: "abc", PRICES)
    with (
        BrokenRecord(conninfo) as record,
        running(Server(record, Prices(PRICES), {"chat": provider})) as url,
    ):
        m = Gateway(repo="tests", transport=HttpTransport(url), clock=FakeClock()).meter(
            "broken", ceiling_usd=1.0
        )
        with pytest.raises(GatewayUnreachable, match="the database went away"):
            m.chat(CHAT, user="hello")


def test_the_reservation_counts_the_schema_and_system_prompt_as_input(conninfo: str) -> None:
    calls: list[str] = []
    prices = {"by-input": Price(input_usd_per_token=0.001, output_usd_per_token=0.0)}
    provider = stand_in(lambda form: calls.append("sent") or "abc", prices)
    model = Model("openai", "by-input")
    # "hi" alone is 2 bytes; the schema and the system prompt are far more than 50.
    with (
        gateway(conninfo, {"chat": provider}, prices) as gw,
        gw.meter("input", ceiling_usd=0.05) as m,
        pytest.raises(CeilingReached),
    ):
        m.chat(model, system="be brief " * 3, user="hi", schema=SCHEMA)
    assert calls == []


def test_a_model_the_settings_do_not_price_is_priced_from_the_pinned_table(conninfo: str) -> None:
    calls: list[str] = []
    provider = stand_in(lambda form: calls.append("sent") or "abc", {"gpt-5.5": Price(0, 0)})
    # Its output allowance, at the pinned table's price, falls between the two ceilings.
    model = Model("openai", "gpt-5.5", max_output_tokens=1000)
    with gateway(conninfo, {"chat": provider}, prices={}) as gw:
        with gw.meter("too small", ceiling_usd=0.02) as m, pytest.raises(CeilingReached):
            m.chat(model, user="hello")
        with gw.meter("enough", ceiling_usd=0.05) as m:
            m.chat(model, user="hello")
    assert calls == ["sent"]


def test_deepseeks_peak_hours_come_from_the_pinned_table(conninfo: str) -> None:
    clock = FakeClock(MONDAY + 2 * HOUR)  # in DeepSeek's peak hours
    sent_at: list[float] = []
    provider = stand_in(lambda form: sent_at.append(clock.now()) or "abc", {DEEPSEEK: Price(0, 0)})
    server = Server(record := Record(conninfo), Prices(), {"chat": provider}, clock=clock)
    with record, running(server) as url:
        gw = Gateway(repo="tests", transport=HttpTransport(url), clock=clock)
        with gw.meter("night", ceiling_usd=1.0, off_peak_only=True) as m:
            m.chat(Model("deepseek", DEEPSEEK, max_output_tokens=10), user="hello")
    assert sent_at == [MONDAY + 4 * HOUR]


def test_the_peak_margin_is_a_setting(tmp_path: Path) -> None:
    path = tmp_path / "settings.toml"
    path.write_text("peak_margin_minutes = 10\n")
    assert (load(path).peak_margin_s, load(None).peak_margin_s) == (600.0, MARGIN_S)


def test_the_gateway_takes_no_address_to_listen_on_but_loopback(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        main(["--host", "0.0.0.0"])
    assert "unrecognized arguments: --host" in capsys.readouterr().err


def test_rate_limits_and_the_retry_budget_are_settings(tmp_path: Path) -> None:
    path = tmp_path / "settings.toml"
    path.write_text(
        "retry_budget_minutes = 3\n"
        "[limits.typesafe]\n"
        "requests_per_second = 80\n"
        "input_tokens_per_second = 100_000\n"
        "[limits.deepseek]\n"
        "calls_at_once = 32\n"
        '[limits.openai."gpt-5.5"]\n'
        "requests_per_second = 166.7\n"
    )
    settings = load(path)
    assert settings.retry_budget_s == 180.0
    assert settings.limits == {
        "typesafe": RateLimit(requests_per_second=80, input_tokens_per_second=100_000),
        "deepseek": RateLimit(calls_at_once=32),
        "openai/gpt-5.5": RateLimit(requests_per_second=166.7),
    }
    assert (load(None).limits, load(None).retry_budget_s) == ({}, BUDGET_S)


def test_a_model_with_an_endpoint_is_sent_there_with_its_providers_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "settings.toml"
    path.write_text('[endpoints.modal."org/a-model"]\nurl = "https://a-model.example/v1"\n')
    endpoints = load(path).endpoints
    monkeypatch.setenv("MODAL_API_KEY", "a-key")
    completion = Completion()
    prices = Prices({"org/a-model": Price(1e-6, 1e-6)})
    chat = LiteLLMChat(prices, endpoints=endpoints, completion=completion)
    form = wire.chat_form(Model("modal", "org/a-model"), user="hi", system=None, schema=SCHEMA)
    assert chat(form).output == '{"n": 1}'
    (sent,) = completion.sent
    assert sent["model"] == "openai/org/a-model"
    assert (sent["api_base"], sent["api_key"]) == ("https://a-model.example/v1", "a-key")
    assert sent["max_retries"] == 0
    assert sent["response_format"]["json_schema"]["schema"] == SCHEMA
    unknown = wire.chat_form(Model("modal", "org/other"), user="hi", system=None, schema=None)
    with pytest.raises(Rejected, match="no endpoint"):
        chat(unknown)
    assert len(completion.sent) == 1


def test_a_model_moved_to_another_endpoint_is_asked_again(
    conninfo: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MODAL_API_KEY", "a-key")
    completion = Completion()
    prices = {"org/a-model": Price(1e-6, 1e-6)}
    model = Model("modal", "org/a-model")

    def ask(url: str) -> bool:
        chat = LiteLLMChat(
            Prices(prices), endpoints={"modal/org/a-model": url}, completion=completion
        )
        with gateway(conninfo, {"chat": chat}, prices) as gw, gw.meter("m", ceiling_usd=1) as m:
            return m.chat(model, user="hi").cached

    assert [ask("https://a.example/v1"), ask("https://a.example/v1")] == [False, True]
    assert [ask("https://b.example/v1"), ask("https://a.example/v1")] == [False, True]
    assert [s["api_base"] for s in completion.sent] == [
        "https://a.example/v1",
        "https://b.example/v1",
    ]


def test_deepseek_gets_thinking_off_its_effort_and_a_strict_function_call() -> None:
    completion = Completion()
    model = Model("deepseek", "deepseek-v4-flash", thinking=False, effort="max", temperature=0)
    form = wire.chat_form(model, user="answer in json", system=None, schema=SCHEMA)
    r = LiteLLMChat(Prices(), completion=completion)(form)
    (sent,) = completion.sent
    assert r.output == '{"n": 1}'
    assert sent["model"] == "deepseek/deepseek-v4-flash"
    assert sent["thinking"] == {"type": "disabled"}
    assert sent["extra_body"] == {"reasoning_effort": "max"}
    assert sent["tool_choice"] == {"type": "function", "function": {"name": "answer"}}
    assert "response_format" not in sent
    assert (sent["temperature"], sent["max_tokens"]) == (0.0, 4096)


@pytest.mark.parametrize(
    ("model", "schema", "tool", "refusal"),
    [
        (Model("typesafe", "a-model"), None, None, "Jev calls take the jev route"),
        (Model("openai", "a-model"), None, "lookup", "to DeepSeek only, not openai"),
        (Model("deepseek", "a-model"), SCHEMA, "answer", "may not be named answer"),
        (Model("deepseek", "a-model", thinking=True), SCHEMA, None, "need thinking off"),
        (Model("deepseek", "a-model", thinking=True), None, "lookup", "need thinking off"),
        (Model("openai", "a-model", thinking=False), None, None, "thinking is a DeepSeek"),
        (Model("deepseek", "a-model", thinking=False), SCHEMA, None, None),
        (Model("deepseek", "a-model", thinking=True), None, None, None),
    ],
)
def test_the_fake_refuses_each_chat_the_gateway_cannot_map_as_the_gateway_does(
    model: Model, schema: dict[str, Any] | None, tool: str | None, refusal: str | None
) -> None:
    tools = [{"name": tool, "description": "", "parameters": SCHEMA}] if tool else None
    form = wire.chat_form(model, user="hello", system=None, schema=schema, tools=tools)
    real = _refusal(lambda: request(form))
    played: list[dict[str, Any]] = []
    fake = FakeGateway(lambda f: played.append(f) or '{"n": 1}', prices={"a-model": Price(0, 1e-4)})
    call = wire.Call(form, "m", "m", 1.0, False, "ann", "tests", None).encode()
    # Twice, so a refusal the fake had cached would show as an answer.
    faked = [_refusal(lambda: wire.decode_response(*fake.send("/chat", call))) for _ in range(2)]
    assert [str(e) if e else None for e in faked] == [str(real) if real else None] * 2
    if refusal is None:
        assert real is None
    else:
        assert refusal in str(real)
        assert (played, [e.cost_usd for e in faked if e]) == ([], [0.0, 0.0])
        assert sum(x.cost_usd for x in fake.record) == 0.0


def _refusal(send: Callable[[], Any]) -> Rejected | None:
    """Return the `Rejected` that `send` raises, or None if it returns."""
    try:
        send()
    except Rejected as e:
        return e
    return None


def test_deepseek_gets_a_strict_function_call_and_image_input() -> None:
    content = [
        {"type": "text", "text": "Read this quotation."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
    ]
    form = chat_form("deepseek", user=content)
    sent = request(form)
    assert sent["messages"] == form["messages"]
    assert sent["thinking"] == {"type": "disabled"}
    assert sent["_skip_mcp_handler"] is True
    assert sent["tools"] == [
        {
            "type": "function",
            "function": {"name": "answer", "parameters": SCHEMA, "strict": True},
        }
    ]
    assert sent["tool_choice"] == {"type": "function", "function": {"name": "answer"}}


def test_deepseek_gets_an_agents_tools_strict_and_returns_the_tools_it_asks_for() -> None:
    lookup = {"name": "lookup", "description": "Find a company.", "parameters": SCHEMA}
    model = Model("deepseek", DEEPSEEK)
    form = wire.chat_form(model, user="Who is Acme?", system=None, schema=SCHEMA, tools=[lookup])
    completion = Completion(['{"n": 7}', '{"n": 1}'], calls=["lookup", "answer"])
    chat = LiteLLMChat(Prices(), completion=completion)
    asked = chat(form)
    assert asked.tool_calls is not None
    turn = wire.tool_turn("", asked.tool_calls, ["Acme Ltd"])
    answered = chat({**form, "messages": form["messages"] + turn})
    first, second = completion.sent
    assert first["tools"] == [
        {"type": "function", "function": {**lookup, "strict": True}},
        {"type": "function", "function": {"name": "answer", "parameters": SCHEMA, "strict": True}},
    ]
    assert (first["tool_choice"], first["thinking"]) == ("required", {"type": "disabled"})
    assert (asked.output, asked.tool_calls) == (
        "",
        [{"id": "call_1", "name": "lookup", "arguments": '{"n": 7}'}],
    )
    assert second["messages"][1:] == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"n": 7}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "Acme Ltd"},
    ]
    # A reply to a form with tools always carries them, so a client can tell an older gateway.
    assert (answered.output, answered.tool_calls) == ('{"n": 1}', [])


def test_openai_gets_one_attempt_and_native_schema_output(conninfo: str) -> None:
    completion = Completion()
    model = Model("openai", "gpt-5.5", effort="low")
    send(conninfo, LiteLLMChat(Prices(), completion=completion), model, schema=SCHEMA)
    (sent,) = completion.sent
    assert sent["max_retries"] == 0
    assert sent["reasoning_effort"] == "low"
    assert sent["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "answer", "schema": SCHEMA, "strict": True},
    }


def chat_form(
    provider: str,
    *,
    user: str | list[dict[str, Any]] = "hello",
    system: str | None = None,
    schema: dict[str, Any] | None = SCHEMA,
) -> dict[str, Any]:
    """The request form of a chat call to a model of `provider`."""
    return wire.chat_form(Model(provider, "a-model"), user=user, system=system, schema=schema)


def test_deepseek_without_a_schema_keeps_its_messages_and_sends_no_response_format() -> None:
    form = chat_form("deepseek", system="Be brief.", schema=None)
    sent = request(form)
    assert sent["messages"] == form["messages"]
    assert "response_format" not in sent


def test_one_form_always_gives_one_request_and_keeps_its_cache_key() -> None:
    form = chat_form("deepseek")
    before = copy.deepcopy(form)
    assert request(form) == request(form)
    assert form == before
    # Its key as of c3e4893: nothing the gateway adds for a provider may change it.
    assert wire.cache_key(form) == (
        "c9cfd6f65fe0c4c44d2fda40b82a2acb342fa66fceca1f8cdd728a274a4114f8"
    )


def test_a_replicate_changes_the_cache_key_but_never_reaches_the_provider() -> None:
    form = chat_form("deepseek")
    second = wire.chat_form(
        Model("deepseek", "a-model"), user="hello", system=None, schema=SCHEMA, replicate=2
    )
    assert wire.cache_key(second) != wire.cache_key(form)
    assert request(second) == request(form)


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_a_provider_that_takes_a_schema_is_sent_the_forms_own_messages(provider: str) -> None:
    form = chat_form(provider)
    sent = request(form)
    assert sent["messages"] == form["messages"]
    assert sent["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "answer", "schema": SCHEMA, "strict": True},
    }


def test_a_reply_carries_the_providers_usage_and_litellms_cost(conninfo: str) -> None:
    model = Model("openai", "gpt-5.5")
    r = send(conninfo, LiteLLMChat(Prices(), completion=Completion()), model)
    # LiteLLM's mock reports 10 input and 20 output tokens, at gpt-5.5's prices in the table.
    assert r.usage == {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
    assert r.cost_usd == pytest.approx(10 * 5e-6 + 20 * 30e-6)


@pytest.mark.parametrize("error", ["BadRequestError", "AuthenticationError"])
def test_a_request_the_provider_refuses_as_malformed_or_unauthorized_is_rejected(
    conninfo: str, error: str
) -> None:
    refusal = getattr(litellm(), error)(message="no", model="gpt-5.5", llm_provider="openai")
    chat = LiteLLMChat(Prices(), completion=Completion(error=refusal))
    with pytest.raises(Rejected):
        send(conninfo, chat, Model("openai", "gpt-5.5"))
    assert [e.error for e in read_record(conninfo)] == ["rejected"]


def test_an_empty_reply_is_paid_and_tried_again(conninfo: str) -> None:
    completion = Completion(text=["", '{"n": 1}'])
    with (
        gateway(conninfo, {"chat": LiteLLMChat(Prices(), completion=completion)}) as gw,
        gw.meter("empty", ceiling_usd=1.0) as m,
    ):
        r = m.chat(Model("openai", "gpt-5.5"), user="hello")
    # LiteLLM's mock reports 10 input and 20 output tokens for each, empty or not.
    each = 10 * 5e-6 + 20 * 30e-6
    assert (r.text, r.attempts) == ('{"n": 1}', 2)
    assert (r.cost_usd, r.first_cost_usd, m.spent_usd) == pytest.approx((2 * each, each, 2 * each))
    assert [(e.error, e.cost_usd) for e in read_record(conninfo)] == [
        ("provider_unavailable", pytest.approx(each)),
        (None, pytest.approx(each)),
    ]


def test_a_failed_calls_paid_attempts_reach_the_caller(conninfo: str) -> None:
    attempts = iter([Attempt(output="", usage={}, cost_usd=0.25)])

    def empty_then_exhausted(form: dict[str, Any]) -> Attempt:
        try:
            return next(attempts)
        except StopIteration:
            raise ProviderExhausted("no balance") from None

    with (
        gateway(conninfo, {"chat": empty_then_exhausted}) as gw,
        gw.meter("paid", ceiling_usd=1.0) as m,
        pytest.raises(ProviderExhausted) as failed,
    ):
        m.chat(CHAT, user="hello")
    assert (failed.value.cost_usd, failed.value.attempts) == (0.25, 2)
    assert (m.spent_usd, m.requests) == (0.25, 2)


def sent_at(clock: FakeClock, times: list[tuple[str, float]], text: str = "abc") -> Provider:
    """A chat provider answering `text` that keeps each attempt's user message and time."""

    def fn(form: dict[str, Any]) -> str:
        times.append((form["messages"][-1]["content"], clock.now()))
        return text

    return stand_in(fn, PRICES)


def test_calls_over_a_providers_request_rate_wait_their_turn(conninfo: str) -> None:
    clock, times = FakeClock(), []
    limits = {"openai": RateLimit(requests_per_second=2)}
    with (
        gateway(conninfo, {"chat": sent_at(clock, times)}, clock=clock, limits=limits) as gw,
        gw.meter("rate", ceiling_usd=1.0) as m,
    ):
        replies = [m.chat(CHAT, user=f"doc {i}") for i in range(4)]
    assert [t for _, t in times] == [0.0, 0.0, 0.5, 1.0]
    assert all(r.attempts == 1 for r in replies)
    with psycopg.connect(conninfo) as conn:
        rows = conn.execute("SELECT attempt, waited_s FROM exchanges ORDER BY id").fetchall()
    assert rows == [(1, 0.0), (1, 0.0), (1, 0.5), (1, 0.5)]


def test_input_tokens_are_estimated_before_sending_and_corrected_from_usage(
    conninfo: str,
) -> None:
    clock, times = FakeClock(), []

    def counted(form: dict[str, Any]) -> Attempt:
        times.append(("", clock.now()))
        return Attempt(output="abc", usage={}, cost_usd=0.0, input_tokens=10)

    # A model's own limit; 400 bytes of input estimate as 100 tokens, which the provider
    # counts as 10. The message, as JSON with its role, is 30 bytes more than its text.
    limits = {"openai/test-chat": RateLimit(input_tokens_per_second=100)}
    with (
        gateway(conninfo, {"chat": counted}, clock=clock, limits=limits) as gw,
        gw.meter("tokens", ceiling_usd=1.0) as m,
    ):
        m.chat(CHAT, user="x" * 370)
        m.chat(CHAT, user="y" * 370)
    # 90 tokens came back with the correction; the second call waits for 10 more.
    assert [t for _, t in times] == pytest.approx([0.0, 0.1])


def test_calls_over_the_limit_on_calls_at_once_wait_first_come_first_served(
    conninfo: str,
) -> None:
    clock, order = FakeClock(), []
    started, release = threading.Event(), threading.Event()

    def slow(form: dict[str, Any]) -> str:
        order.append(form["messages"][-1]["content"])
        if order[-1] == "first":
            started.set()
            assert release.wait(timeout=10)
        return "abc"

    limits = {"openai": RateLimit(calls_at_once=1)}
    with (
        gateway(conninfo, {"chat": stand_in(slow, PRICES)}, clock=clock, limits=limits) as gw,
        gw.meter("at once", ceiling_usd=1.0) as m,
        ThreadPoolExecutor(6) as pool,
    ):
        calls = [pool.submit(m.chat, CHAT, user="first")]
        assert started.wait(timeout=10)
        for i in range(5):
            calls.append(pool.submit(m.chat, CHAT, user=f"next {i}"))
            clock.until_waiting(i + 1)
        assert order == ["first"]
        release.set()
        assert all(c.result(timeout=10).text == "abc" for c in calls)
    assert order == ["first", "next 0", "next 1", "next 2", "next 3", "next 4"]


def test_a_waiting_call_holds_none_of_its_meters_ceiling(conninfo: str) -> None:
    clock, started, release = FakeClock(), threading.Event(), threading.Event()

    def slow(form: dict[str, Any]) -> str:
        if form["messages"][-1]["content"] == "slow":
            started.set()
            assert release.wait(timeout=10)
        return "abc"

    limits = {"openai": RateLimit(calls_at_once=1)}
    providers = {"chat": stand_in(slow, PRICES)}
    with (
        gateway(
            conninfo, providers, {**PRICES, PEAK.name: PRICES[CHAT.name]}, clock, limits=limits
        ) as gw,
        ThreadPoolExecutor(2) as pool,
    ):
        busy = pool.submit(gw.meter("other", ceiling_usd=1.0).chat, CHAT, user="slow")
        assert started.wait(timeout=10)
        m = gw.meter("tight", ceiling_usd=0.15)  # room for one call's 0.10 hold, not two
        waiting = pool.submit(m.chat, CHAT, user="waits")
        clock.until_waiting(1)
        assert m.chat(PEAK, user="another provider").text == "abc"
        release.set()
        assert (busy.result(timeout=10).text, waiting.result(timeout=10).text) == ("abc", "abc")


def test_overload_pauses_that_provider_for_every_caller(conninfo: str) -> None:
    clock, times = FakeClock(), []

    def busy(form: dict[str, Any]) -> str:
        times.append((form["messages"][-1]["content"], clock.now()))
        if times[-1][0] == "first":
            raise ProviderUnavailable("overloaded", status=529, retry_after_s=600)
        return "abc"

    prices = {**PRICES, PEAK.name: PRICES[CHAT.name]}
    providers = {"chat": stand_in(busy, prices)}
    with (
        gateway(conninfo, providers, prices, clock, retry_budget_s=60) as gw,
        gw.meter("pause", ceiling_usd=1.0) as m,
    ):
        with pytest.raises(ProviderUnavailable, match="overloaded"):
            m.chat(CHAT, user="first")  # asked to wait past its budget: unavailable at once
        m.chat(PEAK, user="another provider")
        m.chat(CHAT, user="second")
    assert times == [("first", 0.0), ("another provider", 0.0), ("second", 600.0)]


class ProviderApi:
    """Plays a chat provider's HTTP API under LiteLLM, answering every request with one error.

    Keeps each request's time on `clock`.
    """

    def __init__(
        self,
        clock: FakeClock,
        provider: str,
        status: int,
        body: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> None:
        self.clock, self.provider = clock, provider
        self.status, self.body, self.headers = status, body, headers or {}
        self.sent_at: list[float] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.sent_at.append(self.clock.now())
        return httpx.Response(self.status, json=self.body, headers=self.headers)

    def chat(self) -> LiteLLMChat:
        """The real chat provider, with LiteLLM's HTTP client on this."""
        http = httpx.Client(transport=httpx.MockTransport(self))
        if self.provider == "openai":
            client: Any = openai.OpenAI(api_key="test-key", http_client=http, max_retries=0)
        else:
            client = HTTPHandler(client=http)
        return LiteLLMChat(
            Prices(), completion=functools.partial(litellm().completion, client=client)
        )


CHAT_MODELS = {
    "openai": Model("openai", "gpt-5.5"),
    "deepseek": Model("deepseek", DEEPSEEK),
    "anthropic": Model("anthropic", "claude-opus-4-1"),
}


@pytest.fixture
def provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(name, "test-key")


def call_through(conninfo: str, api: ProviderApi, **settings: Any) -> ChatReply:
    with (
        gateway(conninfo, {"chat": api.chat()}, {}, api.clock, **settings) as gw,
        gw.meter("one", ceiling_usd=1.0) as m,
    ):
        return m.chat(CHAT_MODELS[api.provider], user="hello")


@pytest.mark.parametrize(
    ("provider", "status", "body"),
    [
        (
            "openai",
            429,
            {
                "error": {
                    "message": "You exceeded your current quota, please check your plan and "
                    "billing details.",
                    "type": "insufficient_quota",
                    "param": None,
                    "code": "insufficient_quota",
                }
            },
        ),
        (
            "openai",
            429,
            {
                "error": {
                    "message": "Used up.",
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "credit_balance_exhausted",
                }
            },
        ),
        (
            "openai",
            429,
            {
                "error": {
                    "message": "Used up.",
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "organization_spend_limit_exceeded",
                }
            },
        ),
        (
            "openai",
            429,
            {
                "error": {
                    "message": "Used up.",
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "project_spend_limit_exceeded",
                }
            },
        ),
        (
            "openai",
            429,
            {
                "error": {
                    "message": "Used up.",
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "organization_usage_limit_exceeded",
                }
            },
        ),
        ("deepseek", 402, {"error": {"message": "Insufficient Balance", "type": "unknown_error"}}),
        (
            "anthropic",
            400,
            {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "Your credit balance is too low to access the Anthropic API.",
                },
            },
        ),
        ("anthropic", 402, {"type": "error", "error": {"type": "billing_error", "message": "no"}}),
    ],
    ids=[
        "openai-quota-429",
        "openai-credit-balance-429",
        "openai-org-spend-limit-429",
        "openai-project-spend-limit-429",
        "openai-org-usage-limit-429",
        "deepseek-balance-402",
        "anthropic-credit-400",
        "anthropic-402",
    ],
)
@pytest.mark.usefixtures("provider_keys")
def test_a_used_up_balance_or_cap_is_exhausted_and_never_retried(
    conninfo: str, provider: str, status: int, body: dict[str, Any]
) -> None:
    api = ProviderApi(FakeClock(), provider, status, body, {"retry-after": "1"})
    with pytest.raises(ProviderExhausted):
        call_through(conninfo, api)
    assert len(api.sent_at) == 1
    assert [e.error for e in read_record(conninfo)] == ["provider_exhausted"]


@pytest.mark.parametrize(
    ("provider", "status", "body"),
    [
        ("deepseek", 401, {"error": {"message": "Authentication Fails", "type": "auth"}}),
        ("anthropic", 401, {"type": "error", "error": {"type": "authentication_error"}}),
        ("anthropic", 400, {"type": "error", "error": {"type": "invalid_request_error"}}),
    ],
    ids=["deepseek-401", "anthropic-401", "anthropic-400"],
)
@pytest.mark.usefixtures("provider_keys")
def test_a_malformed_or_unauthorized_request_is_rejected_and_never_retried(
    conninfo: str, provider: str, status: int, body: dict[str, Any]
) -> None:
    api = ProviderApi(FakeClock(), provider, status, body)
    with pytest.raises(Rejected):
        call_through(conninfo, api)
    assert len(api.sent_at) == 1


@pytest.mark.parametrize(
    ("provider", "status", "body", "headers", "wait"),
    [
        (
            "openai",
            429,
            {"error": {"message": "Rate limit reached", "code": "rate_limit_exceeded"}},
            {"retry-after-ms": "1500"},
            1.5,
        ),
        (
            "anthropic",
            529,
            {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
            {"retry-after": "3"},
            3.0,
        ),
        ("deepseek", 503, {"error": {"message": "Server overloaded"}}, {}, 1.0),
    ],
    ids=["openai-rate-429", "anthropic-overloaded-529", "deepseek-busy-503"],
)
@pytest.mark.usefixtures("provider_keys")
def test_overload_is_tried_again_after_the_wait_the_provider_asks_for(
    conninfo: str,
    provider: str,
    status: int,
    body: dict[str, Any],
    headers: dict[str, str],
    wait: float,
) -> None:
    api = ProviderApi(FakeClock(), provider, status, body, headers)
    with pytest.raises(ProviderUnavailable):
        call_through(conninfo, api, retry_budget_s=10)
    assert len(api.sent_at) > 1
    assert api.sent_at[1] - api.sent_at[0] == wait


@pytest.mark.usefixtures("provider_keys")
def test_claudes_raw_usage_and_response_are_recorded_and_returned(conninfo: str) -> None:
    # LiteLLM folds the cache reads into its own input count; the record keeps Claude's.
    usage = {
        "input_tokens": 10,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 90,
        "output_tokens": 3,
    }
    body = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-4-1",
        "content": [{"type": "text", "text": "abc"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": usage,
    }
    http = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body)))
    completion = functools.partial(litellm().completion, client=HTTPHandler(client=http))
    with (
        gateway(conninfo, {"chat": LiteLLMChat(Prices(), completion=completion)}, {}) as gw,
        gw.meter("claude", ceiling_usd=1.0) as m,
    ):
        r = m.chat(CHAT_MODELS["anthropic"], user="hello")
    assert (r.text, r.usage) == ("abc", usage)
    with psycopg.connect(conninfo) as conn:
        row = conn.execute("SELECT usage, response FROM exchanges").fetchone()
    assert row == (usage, body)


@pytest.mark.usefixtures("provider_keys")
def test_a_pdf_is_uploaded_once_for_deepseek_to_parse_and_sent_by_its_file_id(
    conninfo: str,
) -> None:
    pdf = blank_pdf(2)
    uploads: list[bytes] = []
    chats: list[dict[str, Any]] = []

    def api(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/files":
            uploads.append(request.read())
            return httpx.Response(
                200, json={"id": "file-api-1", "object": "file", "bytes": len(pdf)}
            )
        chats.append(json.loads(request.read()))
        if len(chats) == 1:
            return httpx.Response(400, json={"error": {"message": "the context is too long"}})
        return httpx.Response(200, json=DEEPSEEK_REPLY)

    http = httpx.Client(transport=httpx.MockTransport(api))
    deepseek = openai.OpenAI(
        api_key="test-key", base_url="https://api.deepseek.com", http_client=http
    )
    chat = LiteLLMChat(
        Prices(),
        completion=functools.partial(litellm().completion, client=HTTPHandler(client=http)),
        files_api=deepseek,
    )
    model = Model("deepseek", DEEPSEEK, max_output_tokens=16)
    block = files.file_part("prices.pdf", pdf)
    asks = [
        [{"type": "text", "text": f"List the {what}."}, block] for what in ("prices", "vendors")
    ]
    with gateway(conninfo, {"chat": chat}, {}) as gw:
        with gw.meter("refused", ceiling_usd=5.0) as m, pytest.raises(Rejected) as refused:
            m.chat(model, user=asks[0])
        with gw.meter("answered", ceiling_usd=5.0) as m:
            reply = m.chat(model, user=asks[1])
    (upload,) = uploads
    # DeepSeek reads the form's fields in order and refuses a document whose purpose comes late.
    assert upload.index(b'name="purpose"') < upload.index(b'name="file"')
    assert b"\r\n\r\ntext_recognition\r\n" in upload
    assert pdf in upload
    assert [c["messages"][0]["content"] for c in chats] == [
        [{"type": "text", "text": "List the prices."}, {"type": "file", "file_id": "file-api-1"}],
        [{"type": "text", "text": "List the vendors."}, {"type": "file", "file_id": "file-api-1"}],
    ]
    assert reply.text == "OK"
    # The call that uploaded pays to parse the PDF's two pages, though DeepSeek refused its chat.
    assert refused.value.cost_usd == pytest.approx(2 * 0.225 / 1000)
    assert reply.cost_usd < 0.001
    # The record keeps the file's digest, not its bytes; the cache key still covers the bytes.
    with psycopg.connect(conninfo) as conn:
        rows = conn.execute("SELECT key, form::text FROM exchanges ORDER BY id").fetchall()
    forms = [wire.chat_form(model, user=ask, system=None, schema=None) for ask in asks]
    assert [key for key, _ in rows] == [wire.cache_key(form) for form in forms]
    for _, form in rows:
        assert hashlib.sha256(pdf).hexdigest() in form
        assert base64.b64encode(pdf).decode() not in form


#: A DeepSeek chat reply as its API sends one.
DEEPSEEK_REPLY = {
    "id": "c1",
    "object": "chat.completion",
    "created": 1,
    "model": DEEPSEEK,
    "choices": [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}
    ],
    "usage": {"prompt_tokens": 50, "completion_tokens": 1, "total_tokens": 51},
}


#: Jev's questions, by name, as its API takes them.
QUESTIONS = {
    "assay": {
        "type": "choice",
        "instructions": "Which assay is it?",
        "criteria": {"single-cell": None, "bulk": None},
    },
    "depth": {"type": "score", "instructions": "How deep?", "criteria": ["low", "mid", "high"]},
    "human": {"type": "noul", "instructions": "Is it human?"},
}
#: Jev's reply, byte for byte: "human" unanswered, "depth" lacking level 1, a probability with
#: more digits than a float holds, and an answer type newer than the SDK.
JEV_BODY = (
    b'{"model": "jev-1.14.0", "answers": {'
    b'"assay": {"type": "choice", "choice": "bulk", "confidence": 0.62,'
    b' "probabilities": {"single-cell": 0.12345678901234567891, "bulk": 0.8765432109876543}},'
    b' "depth": {"type": "score", "score": 1.5, "confidence": 0.5,'
    b' "legend": {"0": "low", "1": "mid", "2": "high"}, "probabilities": {"0": 0.25, "2": 0.75}},'
    b' "later": {"type": "rank", "order": ["b", "a"]}},'
    b' "usage": {"input_tokens": 120, "output_tokens": 12}}'
)
JEV_MODEL = Model("typesafe", "jev-1.14.0")


class JevApi:
    """Plays Jev's HTTP API under TypeSafe's SDK: keeps each request, answers each the same.

    With `times`, only the first `times` requests get that answer, and the rest `JEV_BODY`.
    """

    def __init__(
        self,
        status: int = 200,
        body: bytes = JEV_BODY,
        error: Exception | None = None,
        *,
        times: int | None = None,
        retry_after: str = "0",
    ) -> None:
        self.status, self.body, self.error = status, body, error
        self.times, self.retry_after = times, retry_after
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        # Retry-After 0: were the SDK's own retries on, they would come at once and be counted.
        headers = {"content-type": "application/json", "retry-after": self.retry_after}
        if self.times is not None and len(self.requests) > self.times:
            return httpx2.Response(200, content=JEV_BODY, headers=headers)
        if self.error is not None:
            raise self.error
        return httpx2.Response(self.status, content=self.body, headers=headers)

    def jev(self) -> TypeSafeJev:
        """The real Jev provider, with this playing Jev."""
        return TypeSafeJev(Prices(), api_key="test-key", transport=httpx2.MockTransport(self))


def ask(conninfo: str, provider: Provider, model: Model = JEV_MODEL) -> JevReply:
    """Send one Jev call through a fresh gateway whose Jev provider is `provider`."""
    with (
        gateway(conninfo, {"jev": provider}, prices={}) as gw,
        gw.meter("one", ceiling_usd=1.0) as m,
    ):
        return m.jev(model, description="GSE1: bulk RNA-seq", questions=QUESTIONS)


def test_jevs_answers_pass_through_untouched_to_the_record_and_back(conninfo: str) -> None:
    api = JevApi()
    sent = json.loads(JEV_BODY)
    with (
        gateway(conninfo, {"jev": api.jev()}, prices={}) as gw,
        gw.meter("pass", ceiling_usd=1.0) as m,
    ):
        first = m.jev(JEV_MODEL, description="GSE1: bulk RNA-seq", questions=QUESTIONS)
        again = m.jev(JEV_MODEL, description="GSE1: bulk RNA-seq", questions=QUESTIONS)
    for r in (first, again):
        assert json.dumps(r.answers) == json.dumps(sent["answers"])  # key order included
        assert "human" not in r.answers
        assert r.answers["depth"]["probabilities"] == {"0": 0.25, "2": 0.75}
        assert r.answers["assay"]["probabilities"]["single-cell"] == 0.12345678901234567891
        assert r.answers["later"] == {"type": "rank", "order": ["b", "a"]}
    assert (first.cached, again.cached) == (False, True)
    assert first.usage == {"input_tokens": 120, "output_tokens": 12}
    assert first.cost_usd == pytest.approx(120 * 0.042e-6)  # the pinned table's Jev input price
    (request,) = api.requests
    assert json.loads(request.content) == {
        "state": "GSE1: bulk RNA-seq",
        "model": "jev-1.14.0",
        "questions": QUESTIONS,
    }
    with psycopg.connect(conninfo) as conn:
        row = conn.execute("SELECT reply, response FROM exchanges WHERE NOT cached").fetchone()
    assert row is not None
    assert json.dumps(row[0]) == json.dumps({"answers": sent["answers"]})
    assert row[1] == sent


@pytest.mark.parametrize(
    "api",
    [
        JevApi(529, b'{"error": "overloaded"}', times=1),
        JevApi(429, b'{"error": "rate limited"}', times=1),
        JevApi(503, b"", times=1),
        JevApi(error=httpx2.ConnectError("refused"), times=1),
        JevApi(
            body=b'{"model": "jev-1.14.0", "answers": {},'
            b' "usage": {"input_tokens": 9, "output_tokens": 0}}',
            times=1,
        ),
    ],
    ids=["overloaded", "rate-limited", "unavailable", "unreachable", "no-answers"],
)
def test_a_jev_failure_is_tried_again_by_the_gateway_alone(conninfo: str, api: JevApi) -> None:
    r = ask(conninfo, api.jev())
    assert (r.attempts, len(api.requests)) == (2, 2)  # the SDK tried nothing again itself
    assert [e.error for e in read_record(conninfo)] == ["provider_unavailable", None]


def test_jevs_used_up_balance_is_exhausted_and_never_retried(conninfo: str) -> None:
    api = JevApi(402, b'{"detail": "insufficient balance"}')
    with pytest.raises(ProviderExhausted):
        ask(conninfo, api.jev())
    assert len(api.requests) == 1


def test_jev_is_tried_again_after_the_wait_it_asks_for(conninfo: str) -> None:
    api = JevApi(429, b'{"error": "rate limited"}', times=1, retry_after="2")
    assert ask(conninfo, api.jev()).attempts == 2
    with psycopg.connect(conninfo) as conn:
        rows = conn.execute("SELECT attempt, waited_s FROM exchanges ORDER BY id").fetchall()
    assert rows == [(1, 0.0), (2, 2.0)]


@pytest.mark.parametrize("status", [400, 401, 422])
def test_a_jev_request_refused_as_malformed_or_unauthorized_is_rejected_unretried(
    conninfo: str, status: int
) -> None:
    api = JevApi(status, b'{"detail": "no"}')
    with pytest.raises(Rejected):
        ask(conninfo, api.jev())
    assert len(api.requests) == 1
    assert [e.error for e in read_record(conninfo)] == ["rejected"]


#: OpenAI's Decisions API answering `QUESTIONS`: "human" refused, as Jev leaves one out.
DECISIONS_BODY = {
    "answers": [
        {
            "type": "choice",
            "name": "assay",
            "choice": "bulk",
            "confidence": 0.62,
            "probabilities": [
                {"value": "single-cell", "probability": 0.12},
                {"value": "bulk", "probability": 0.88},
            ],
        },
        {
            "type": "score",
            "name": "depth",
            "score": 1.5,
            "confidence": 0.5,
            "probabilities": [
                {"value": 0, "label": "low", "probability": 0.25},
                {"value": 2, "label": "high", "probability": 0.75},
            ],
        },
        {"type": "refusal", "name": "human", "refusal": "cannot tell"},
    ],
    "usage": {"input_tokens": 120, "output_tokens": 0},
}
DECISIONS_MODEL = Model("openai", "gpt-6-luna")


class DecisionsApi:
    """Plays OpenAI's Decisions API under OpenAI's SDK: keeps each request, answers each the same.

    With `times`, only the first `times` requests get that answer, and the rest `DECISIONS_BODY`.
    """

    def __init__(
        self, status: int = 200, body: Any = DECISIONS_BODY, *, times: int | None = None
    ) -> None:
        self.status, self.body, self.times = status, body, times
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        headers = {"retry-after": "0"}
        if self.times is not None and len(self.requests) > self.times:
            return httpx.Response(200, json=DECISIONS_BODY, headers=headers)
        return httpx.Response(self.status, json=self.body, headers=headers)

    def decisions(self, prices: Mapping[str, Price] | None = None) -> OpenAIDecisions:
        """The real Decisions provider, with this playing the API."""
        transport = httpx.MockTransport(self)
        return OpenAIDecisions(Prices(prices), api_key="test-key", transport=transport)


def test_decisions_answer_jevs_questions_in_jevs_shape_at_the_routes_price(
    conninfo: str,
) -> None:
    prices = {"gpt-6-luna": Price(1e-6, 8e-6), "jev:gpt-6-luna": Price(0.1e-6, 0.0)}
    api = DecisionsApi()
    with (
        gateway(conninfo, {"jev": api.decisions(prices)}, prices=prices) as gw,
        gw.meter("pass", ceiling_usd=1.0) as m,
    ):
        first = m.jev(DECISIONS_MODEL, description="GSE1: bulk RNA-seq", questions=QUESTIONS)
        again = m.jev(DECISIONS_MODEL, description="GSE1: bulk RNA-seq", questions=QUESTIONS)
    assert first.answers == {
        "assay": {
            "type": "choice",
            "choice": "bulk",
            "confidence": 0.62,
            "probabilities": {"single-cell": 0.12, "bulk": 0.88},
        },
        "depth": {
            "type": "score",
            "score": 1.5,
            "confidence": 0.5,
            "legend": {"0": "low", "2": "high"},
            "probabilities": {"0": 0.25, "2": 0.75},
        },
    }
    assert (first.cached, again.cached, again.answers) == (False, True, first.answers)
    assert first.cost_usd == pytest.approx(120 * 0.1e-6)
    (request,) = api.requests
    assert request.url.path == "/v1/decisions"
    assert json.loads(request.content) == {
        "model": "gpt-6-luna",
        "input": "GSE1: bulk RNA-seq",
        "questions": [
            {
                "type": "choice",
                "name": "assay",
                "instructions": "Which assay is it?",
                "choices": [
                    {"value": "single-cell", "description": "single-cell"},
                    {"value": "bulk", "description": "bulk"},
                ],
            },
            {
                "type": "score",
                "name": "depth",
                "instructions": "How deep?",
                "levels": [
                    {"label": "low", "description": "low"},
                    {"label": "mid", "description": "mid"},
                    {"label": "high", "description": "high"},
                ],
            },
            {"type": "predicate", "name": "human", "instructions": "Is it human?"},
        ],
    }
    with psycopg.connect(conninfo) as conn:
        row = conn.execute("SELECT response FROM exchanges WHERE NOT cached").fetchone()
    assert row is not None
    assert row[0] == DECISIONS_BODY


@pytest.mark.parametrize(
    ("api", "error", "sent"),
    [
        (DecisionsApi(429, {"error": {"message": "slow down"}}, times=1), None, 2),
        (DecisionsApi(500, {"error": {"message": "oops"}}, times=1), None, 2),
        (DecisionsApi(429, {"error": {"code": "insufficient_quota"}}), ProviderExhausted, 1),
        (DecisionsApi(400, {"error": {"message": "bad question"}}), Rejected, 1),
        (DecisionsApi(401, {"error": {"message": "no key"}}), Rejected, 1),
    ],
    ids=["rate-limited", "server-error", "quota-used-up", "malformed", "unauthorized"],
)
def test_a_decisions_failure_is_retried_by_the_gateway_alone_or_not_at_all(
    conninfo: str, api: DecisionsApi, error: type[Exception] | None, sent: int
) -> None:
    prices = {"jev:gpt-6-luna": Price(0.1e-6, 0.0)}
    if error is None:
        assert ask(conninfo, api.decisions(prices), DECISIONS_MODEL).attempts == 2
    else:
        with pytest.raises(error):
            ask(conninfo, api.decisions(prices), DECISIONS_MODEL)
    assert len(api.requests) == sent


def test_a_jev_call_goes_to_the_provider_its_model_names(conninfo: str) -> None:
    jev, decisions = JevApi(), DecisionsApi()
    prices = {"jev:gpt-6-luna": Price(0.1e-6, 0.0)}
    route = ByProvider({"typesafe": jev.jev(), "openai": decisions.decisions(prices)})
    with (
        gateway(conninfo, {"jev": route}, prices=prices) as gw,
        gw.meter("both", ceiling_usd=1.0) as m,
    ):
        m.jev(JEV_MODEL, description="GSE1", questions=QUESTIONS)
        m.jev(DECISIONS_MODEL, description="GSE1", questions=QUESTIONS)
        with pytest.raises(Rejected):
            m.jev(Model("deepseek", "deepseek-v4-flash"), description="GSE1", questions=QUESTIONS)
    assert (len(jev.requests), len(decisions.requests)) == (1, 1)


def test_a_question_the_decisions_api_has_no_type_for_is_rejected_unsent(conninfo: str) -> None:
    prices = {"jev:gpt-6-luna": Price(0.1e-6, 0.0)}
    api = DecisionsApi()
    with (
        gateway(conninfo, {"jev": api.decisions(prices)}, prices=prices) as gw,
        gw.meter("one", ceiling_usd=1.0) as m,
        pytest.raises(Rejected),
    ):
        m.jev(DECISIONS_MODEL, description="GSE1", questions={"x": {"type": "rank"}})
    assert api.requests == []


@pytest.mark.parametrize(
    "model",
    [dataclasses.replace(JEV_MODEL, temperature=0.0), Model("openai", "jev-1.14.0")],
    ids=["a-setting-jev-does-not-take", "not-a-typesafe-model"],
)
def test_a_jev_call_jev_cannot_take_is_rejected_unsent(conninfo: str, model: Model) -> None:
    api = JevApi()
    with pytest.raises(Rejected):
        ask(conninfo, api.jev(), model)
    assert api.requests == []


def test_a_gateway_with_no_jev_key_rejects_jev_calls(
    conninfo: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(Rejected, match="API key"):
        ask(conninfo, TypeSafeJev(Prices()))


# The next test without its price lookup, whose LiteLLM import is too slow for the default run.
def test_importing_the_server_loads_no_litellm_and_keeps_the_price_table_local() -> None:
    code = (
        "import os, sys\n"
        "from labllm.server import Prices\n"
        "print('litellm' in sys.modules, os.environ['LITELLM_LOCAL_MODEL_COST_MAP'])\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "LITELLM_LOCAL_MODEL_COST_MAP"}
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env
    )
    assert out.stdout.split() == ["False", "True"]


@pytest.mark.slow
def test_the_server_imports_litellm_only_to_use_it_and_never_downloads_prices() -> None:
    code = (
        "import os, sys\n"
        "from labllm.server import Prices\n"
        "before = 'litellm' in sys.modules\n"
        "Prices().price({'model': 'gpt-5.5', 'provider': 'openai'})\n"
        "print(before, os.environ['LITELLM_LOCAL_MODEL_COST_MAP'])\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "LITELLM_LOCAL_MODEL_COST_MAP"}
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env
    )
    assert out.stdout.split() == ["False", "True"]
