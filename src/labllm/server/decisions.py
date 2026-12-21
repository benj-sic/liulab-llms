"""OpenAI's Decisions API on the jev route: Jev's questions in, answers in Jev's shape out."""

import threading
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from labllm.errors import ProviderExhausted, ProviderUnavailable, Rejected
from labllm.server.app import Attempt, Provider, retry_after_s
from labllm.server.prices import Prices

if TYPE_CHECKING:
    import httpx
    import openai

#: The SDK's errors for a request OpenAI calls malformed or unauthorized.
_REFUSALS = (
    "BadRequestError",
    "AuthenticationError",
    "PermissionDeniedError",
    "NotFoundError",
    "UnprocessableEntityError",
)
#: How OpenAI's error body says a balance or cap is used up, besides a 402 status.
_USED_UP = (
    "insufficient_quota",
    "credit_balance_exhausted",
    "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded",
    "organization_usage_limit_exceeded",
)


class OpenAIDecisions:
    """Sends a Jev form to OpenAI's ``/v1/decisions``, once, with the SDK's retries off.

    A ``noul`` question is sent as a ``predicate``, a ``choice`` as a ``choice`` and a ``score``
    as a ``score``; the answers come back keyed by question name as Jev gives them. A question
    the API refuses is left out, as Jev leaves out one it does not answer.

    Parameters
    ----------
    prices
        Prices each response from its usage. A price named ``jev:<model>`` in the settings
        prices this route apart from the same model's chat calls.
    api_key
        OpenAI's key. By default the SDK reads ``OPENAI_API_KEY`` at the first call.
    transport
        An ``httpx`` transport under the SDK, so a test can play the API.
    """

    def __init__(
        self,
        prices: Prices,
        *,
        api_key: str | None = None,
        transport: "httpx.BaseTransport | None" = None,
    ) -> None:
        self._prices = prices
        self._api_key = api_key
        self._transport = transport
        self._client: openai.OpenAI | None = None
        self._lock = threading.Lock()

    def __call__(self, form: dict[str, Any]) -> Attempt:
        """Send `form` once and return the answers in Jev's shape.

        Raises
        ------
        ProviderExhausted
            OpenAI says the balance or a spend limit is used up.
        Rejected
            OpenAI refused the request as malformed or unauthorized, or the form asks for
            something the Decisions API does not take.
        ProviderUnavailable
            OpenAI failed in any other way, or its response lacks its answers or usage.
        """
        request = _request(form)
        import openai

        try:
            body = cast(
                "dict[str, Any]", self._sdk().post("/decisions", body=request, cast_to=object)
            )
        except openai.APIStatusError as e:
            text = str(e)
            if e.status_code == 402 or any(m in text for m in _USED_UP):
                raise ProviderExhausted(f"OpenAI says the balance is used up: {e}") from e
            if type(e).__name__ in _REFUSALS:
                raise Rejected(f"OpenAI refused the request: {e}") from e
            raise ProviderUnavailable(
                f"OpenAI failed: {e}",
                status=e.status_code,
                retry_after_s=retry_after_s(e.response.headers),
            ) from e
        except openai.APIConnectionError as e:
            raise ProviderUnavailable(f"OpenAI failed: {e}") from e
        try:
            answers = _answers(body["answers"])
            usage = body["usage"]
            input_tokens = usage["input_tokens"]
            cost = self._prices.tokens_cost(form, input_tokens, usage.get("output_tokens", 0))
        except (KeyError, TypeError) as e:
            raise ProviderUnavailable(f"the response lacks its answers or usage: {e!r}") from e
        return Attempt(
            output=answers, usage=usage, cost_usd=cost, response=body, input_tokens=input_tokens
        )

    def _sdk(self) -> "openai.OpenAI":
        with self._lock:
            if self._client is None:
                import httpx
                import openai

                http = None if self._transport is None else httpx.Client(transport=self._transport)
                self._client = openai.OpenAI(api_key=self._api_key, max_retries=0, http_client=http)
            return self._client


class ByProvider:
    """One route served by several providers, each picked by the form's ``provider``."""

    def __init__(self, providers: Mapping[str, Provider]) -> None:
        self._providers = dict(providers)

    def __call__(self, form: dict[str, Any]) -> Attempt:
        """Send `form` to its provider's sender. Raises ``Rejected`` for a provider not served."""
        provider = self._providers.get(form["provider"])
        if provider is None:
            raise Rejected(f"the {form['route']} route does not serve {form['provider']} models")
        return provider(form)


def _request(form: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(form.get("questions"), dict) or not isinstance(form.get("description"), str):
        raise Rejected("a Jev call needs a description and its questions by name")
    unused = [k for k in ("thinking", "effort", "temperature") if form["settings"][k] is not None]
    if unused:
        raise Rejected(f"the Decisions API takes no {', '.join(unused)}")
    questions = [_question(name, q) for name, q in form["questions"].items()]
    return {"model": form["model"], "input": form["description"], "questions": questions}


def _question(name: str, q: Mapping[str, Any]) -> dict[str, Any]:
    kind, instructions = q.get("type"), q.get("instructions")
    sent: dict[str, Any] = {"name": name, "instructions": instructions}
    if kind == "noul":
        return {"type": "predicate", **sent}
    if kind == "choice" and isinstance(q.get("criteria"), Mapping):
        choices = [_option("value", k, d) for k, d in q["criteria"].items()]
        return {"type": "choice", **sent, "choices": choices}
    if kind == "score" and isinstance(q.get("criteria"), list):
        levels = [_option("label", str(level), None) for level in q["criteria"]]
        return {"type": "score", **sent, "levels": levels}
    raise Rejected(f"the Decisions API has no question like {name!r}'s")


def _option(field: str, value: str, description: Any) -> dict[str, Any]:
    return {field: value, "description": value if description is None else str(description)}


def _answers(answers: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for a in answers:
        kind, name = a["type"], a["name"]
        if kind == "predicate":
            out[name] = {"type": "noul", "noul": a["probability"]}
        elif kind == "choice":
            out[name] = {
                "type": "choice",
                "choice": a["choice"],
                "confidence": a.get("confidence"),
                "probabilities": {p["value"]: p["probability"] for p in a["probabilities"]},
            }
        elif kind == "score":
            out[name] = {
                "type": "score",
                "score": a["score"],
                "confidence": a.get("confidence"),
                "legend": {str(p["value"]): p["label"] for p in a["probabilities"]},
                "probabilities": {str(p["value"]): p["probability"] for p in a["probabilities"]},
            }
    return out
