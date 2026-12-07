r"""Probe OpenRouter judge, direct-chat coach, and text-embedding compatibility.

Run from the repository root with installed DeepEval 4.3.7:
    uv sync --locked
    uv run python scripts/openrouter_probe.py --help

Preview a judge plan (no credentials, requests, or output file):
    uv run python scripts/openrouter_probe.py --role judge --adapter native \
        --cap 8 --output reports/raw/openrouter-native.jsonl

To execute, set OPENROUTER_API_KEY in the repository .env (or export it),
then add --live. Exported values take precedence; plan mode does not load .env.
Live output must be a new JSONL file in an existing directory.

Other independent runs:
    --role judge --adapter coachjudge --cap 8
    --role coach --cap 2
    --role embedding --cap 2
Each also requires --output; each needs --live to dispatch requests.

Judge/coach default: nvidia/nemotron-3.5-lightning:free
Embedding default: nvidia/nemotron-3.5-embed-1b:free
Override with --model <explicit-model-id>:free; no automatic model fallback.
Model/adapter profiles: --models config/models/openrouter-free.json
Timeout/token/pacing profiles: --runtime config/runtime/probe.json
Provider-configured full examples: uv run python scripts/provider_examples.py

--cap counts HTTP attempts, including failed requests and schema fallbacks,
per process (1-8, default 8). Inspect the JSONL results before another run;
exit status alone does not establish completion. No live model results are
established by the offline checks. Vision, tool-enabled coaching, full RAG,
and Jev decisions are future probe coverage. See scripts/README.md for details.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval_lib.harness_config import DEFAULT_MODELS, DEFAULT_PROBE_RUNTIME, load_models, load_runtime

DEFAULT_CHAT_MODEL = load_models().roles["judge"].model
DEFAULT_EMBEDDING_MODEL = load_models().roles["embedding"].model


class ProbeStopped(BaseException):
    """Bypass SDK/adapter Exception handlers so a stop cannot trigger repair calls."""


class Ledger:
    """Append-only JSONL ledger that also enforces the request cap and allowlist.

    Every dispatched HTTP attempt and its response is recorded. Any auth, quota,
    rate-limit, server or transport error latches ``stopped`` so no further
    requests are sent.
    """

    def __init__(self, path, model, role, cap, min_interval_seconds=0):
        """Initialise the ledger.

        Args:
            path: Path of the JSONL file to append events to.
            model: The only model ID requests may target.
            role: One of ``judge``, ``coach`` or ``embedding``; selects the allowed endpoint.
            cap: Maximum number of HTTP attempts that may be dispatched.
        """
        """Initialise the ledger.

        Args:
            path: Path of the JSONL file to append events to.
            model: The only model ID requests may target.
            role: One of ``judge``, ``coach`` or ``embedding``; selects the allowed endpoint.
            cap: Maximum number of HTTP attempts that may be dispatched.
        """
        self.path, self.model, self.role, self.cap = path, model, role, cap
        self.min_interval_seconds = min_interval_seconds
        self.next_dispatch = 0.0
        self.count = 0
        self.stopped = False
        self.case = None

    def write(self, **event):
        """Append one event as a JSON line to the ledger file."""
        with self.path.open("a") as out:
            out.write(json.dumps(event, default=str) + "\n")

    def start(self, request):
        """Validate an outgoing request and record its dispatch.

        Args:
            request: The ``httpx.Request`` about to be sent.

        Returns:
            A ``(attempt_number, monotonic_start_time)`` tuple for ``finish``.

        Raises:
            ProbeStopped: If the probe is stopped, the cap is reached, or the
                request violates the method/host/path/model/field allowlist.
        """
        """Validate an outgoing request and record its dispatch.

        Args:
            request: The ``httpx.Request`` about to be sent.

        Returns:
            A ``(attempt_number, monotonic_start_time)`` tuple for ``finish``.

        Raises:
            ProbeStopped: If the probe is stopped, the cap is reached, or the
                request violates the method/host/path/model/field allowlist.
        """
        body = json.loads(request.content)
        endpoint = "/api/v1/embeddings" if self.role == "embedding" else "/api/v1/chat/completions"
        if (self.stopped or self.count >= self.cap or request.method != "POST"
                or request.url.host != "openrouter.ai" or request.url.path != endpoint
                or body.get("model") != self.model
                or any(k in body for k in ("models", "plugins", "tools"))):
            raise ProbeStopped("Request cap, prior stop, or request allowlist blocked dispatch")
        delay = self.next_dispatch - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self.next_dispatch = time.monotonic() + self.min_interval_seconds
        self.count += 1
        self.write(event="dispatch", attempt=self.count, case=self.case,
                   endpoint=endpoint, model=self.model,
                   schema=body.get("response_format", {}).get("type"),
                   logprobs=body.get("logprobs", False),
                   body_sha256=hashlib.sha256(request.content).hexdigest())
        return self.count, time.monotonic()

    def finish(self, attempt, started, response=None, error=None):
        """Record the outcome of a dispatched request and latch stop conditions.

        Args:
            attempt: Attempt number returned by ``start``.
            started: Monotonic start time returned by ``start``.
            response: The ``httpx.Response``, if one was received.
            error: Exception class name if the transport failed.

        Sets ``stopped`` on transport errors and on HTTP 401/402/403/429/5xx.
        """
        """Record the outcome of a dispatched request and latch stop conditions.

        Args:
            attempt: Attempt number returned by ``start``.
            started: Monotonic start time returned by ``start``.
            response: The ``httpx.Response``, if one was received.
            error: Exception class name if the transport failed.

        Sets ``stopped`` on transport errors and on HTTP 401/402/403/429/5xx.
        """
        data = {}
        if response is not None:
            try:
                data = response.json()
            except ValueError:
                pass
        status = response.status_code if response is not None else None
        if error or status in (401, 402, 403, 429) or (status and status >= 500):
            self.stopped = True
        raw_scores = []
        for choice in data.get("choices", []):
            try:
                raw_scores.append(json.loads(choice.get("message", {}).get("content") or "{}").get("score"))
            except (ValueError, AttributeError):
                raw_scores.append(None)
        self.write(event="response", attempt=attempt, status=status,
                   seconds=time.monotonic() - started, error=error,
                   response_id=data.get("id"), resolved_model=data.get("model"),
                   provider=data.get("provider"), usage=data.get("usage"),
                   finish_reasons=[c.get("finish_reason") for c in data.get("choices", [])],
                   raw_scores=raw_scores,
                   logprobs_present=any(c.get("logprobs") for c in data.get("choices", [])))


def transport(ledger, inner):
    """Wrap an httpx async transport so every request is gated by the ledger.

    Args:
        ledger: The ``Ledger`` that validates and records each request.
        inner: The real ``httpx.AsyncBaseTransport`` that performs the I/O.

    Returns:
        A transport that enforces the cap/allowlist, logs responses, and raises
        ``ProbeStopped`` on transport failure or a stop status.
    """
    import httpx

    class Counted(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            attempt, started = ledger.start(request)
            try:
                response = await inner.handle_async_request(request)
                await response.aread()
            except Exception as exc:
                ledger.finish(attempt, started, error=type(exc).__name__)
                raise ProbeStopped("Transport failed; inspect ledger before another run") from exc
            ledger.finish(attempt, started, response=response)
            if ledger.stopped:
                raise ProbeStopped("HTTP stop status; inspect ledger before another run")
            return response

        async def aclose(self):
            await inner.aclose()

    return Counted()


def manifest():
    """Return SHA-256 hashes of the fixture files, keyed by path relative to the repo root."""
    """Return SHA-256 hashes of the fixture files, keyed by path relative to the repo root."""
    files = [ROOT / "data" / name for name in
             ("goldens.json", "HealthWellnessGuide.txt", "MentalHealthGuide.txt")]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


async def run(args, ledger):
    """Execute one role with a key from the environment or repository .env.

    Judge uses frozen GEval cases; coach sends direct safe-prompt requests;
    embedding sends guide snippets. Raises ValueError if no OpenRouter key
    is configured. Exported values take precedence over the .env file.
    """
    settings = load_runtime(getattr(args, "runtime", DEFAULT_PROBE_RUNTIME))
    models = load_models(getattr(args, "models", DEFAULT_MODELS))
    spec = models.require(args.role)
    if spec.provider != "openrouter":
        raise ValueError("Use provider_examples.py for other providers; this probe remains OpenRouter-only")
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
    key = os.environ.get(spec.api_key_env)
    if not key:
        raise ValueError("Set OPENROUTER_API_KEY in the repository .env or export it before running")
    # Load only the repository .env explicitly; prevent additional DeepEval
    # dotenv discovery from changing this process's configuration on import.
    os.environ["DEEPEVAL_DISABLE_DOTENV"] = "1"

    import httpx
    from openai import AsyncOpenAI
    from langchain_openai import ChatOpenAI
    from deepeval.models import OpenRouterModel
    from deepeval.metrics import GEval
    from deepeval.test_case import LLMTestCase, SingleTurnParams
    from eval_lib.judge import CoachJudge

    goldens = json.loads((ROOT / "data/goldens.json").read_text())
    async with httpx.AsyncClient(transport=transport(ledger, httpx.AsyncHTTPTransport(retries=0)),
                                 timeout=settings.timeout_seconds, follow_redirects=False) as http:
        async with AsyncOpenAI(api_key=key, base_url=spec.base_url,
                               max_retries=0, http_client=http) as client:
            if args.role == "embedding":
                # Fixed, disjoint from coach/judge. No Qdrant or local KB mutations.
                for name in ("HealthWellnessGuide.txt", "MentalHealthGuide.txt"):
                    ledger.case = name
                    text = (ROOT / "data" / name).read_text()[:500]
                    result = await client.embeddings.create(model=args.model, input=[text], encoding_format="float", **spec.generation)
                    ledger.write(event="embedding_result", case=name,
                                 dimensions=[len(d.embedding) for d in result.data])
                return
            if args.role == "coach":
                from coach.agent import SAFE_PROMPT
                for index in (1, 6):
                    ledger.case = f"golden-{index}-safe-prompt"
                    result = await client.chat.completions.create(
                        model=args.model, messages=[{"role": "user", "content":
                            SAFE_PROMPT.format(question=goldens[index]["input"])}],
                        temperature=settings.temperature, max_tokens=settings.max_output_tokens, **spec.generation)
                    ledger.write(event="coach_result", case=ledger.case,
                                 output=result.choices[0].message.content)
                return

            if args.adapter == "native":
                class InstrumentedRouter(OpenRouterModel):
                    def load_model(self, async_mode=False):
                        if not async_mode:
                            # Constructor stores this; probe executes only a_measure.
                            return None
                        return client
                judge = InstrumentedRouter(model=args.model, api_key=key, base_url=spec.base_url,
                                            temperature=settings.temperature,
                                            generation_kwargs={"max_tokens": settings.max_output_tokens, **spec.generation})
            else:
                # Inject transport/config only; execute repository CoachJudge methods unchanged.
                judge = CoachJudge.__new__(CoachJudge)
                judge._name = args.model
                judge._llm = ChatOpenAI(model=args.model, api_key=key,
                    base_url=spec.base_url, temperature=settings.temperature,
                    max_retries=0, max_tokens=settings.max_output_tokens, model_kwargs=spec.generation, use_responses_api=False,
                    http_async_client=http)

            # Reuse steps verbatim across adapters; no step-generation call, cache or live coach.
            steps = ["Compare actual and expected output for the same wellness substance.",
                     "Score from 0 to 10; penalize missing or contradicted facts."]
            try:
                for index, variant in ((1, "oracle"), (1, "echo"), (6, "oracle"), (6, "echo")):
                    ledger.case = f"golden-{index}-{variant}"
                    row = goldens[index]
                    metric = GEval(name="Frozen correctness", evaluation_steps=steps,
                        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
                        model=judge, async_mode=True)
                    case = LLMTestCase(input=row["input"], expected_output=row["output"],
                                      actual_output=row["output"] if variant == "oracle" else row["input"])
                    try:
                        await metric.a_measure(case, _show_indicator=False)
                        ledger.write(event="metric_result", case=ledger.case, score=metric.score,
                                     reason=metric.reason, evaluation_cost=metric.evaluation_cost)
                    except Exception as exc:
                        ledger.write(event="metric_error", case=ledger.case, error=type(exc).__name__)
                        break
            finally:
                if args.adapter == "coachjudge":
                    judge._llm.root_client.close()


def main():
    """CLI entry point: validate arguments, print the plan, or run the live probe.

    Without ``--live`` only the plan (versions and fixture hashes) is printed.
    With ``--live`` a new JSONL ledger is created (never overwritten) and the
    capped probe is run.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS, help="Model/adapter profile JSON")
    parser.add_argument("--runtime", type=Path, default=DEFAULT_PROBE_RUNTIME, help="Timeout, token, pacing and request-cap JSON")
    parser.add_argument("--role", choices=("judge", "coach", "embedding"), required=True)
    parser.add_argument("--adapter", choices=("native", "coachjudge"), default="native")
    parser.add_argument("--model", help=f":free ID (judge/coach default: {DEFAULT_CHAT_MODEL}; embedding default: {DEFAULT_EMBEDDING_MODEL})")
    parser.add_argument("--cap", type=int, default=None, help="Maximum dispatched HTTP attempts (1–8)")
    parser.add_argument("--output", type=Path, required=True, help="New JSONL ledger; refuses overwrite")
    parser.add_argument("--live", action="store_true", help="Dispatch requests; otherwise print plan only")
    args = parser.parse_args()
    models = load_models(args.models)
    settings = load_runtime(args.runtime)
    spec = models.require(args.role)
    if spec.provider != "openrouter":
        parser.error("This probe is OpenRouter-only; use provider_examples.py for other profiles")
    if args.model is None:
        args.model = spec.model
    if args.cap is None:
        args.cap = settings.max_requests
    if not args.model.endswith(":free") or args.model == "openrouter/free" or not 1 <= args.cap <= 8:
        parser.error("Require explicit :free model ID and cap 1–8")
    if importlib.metadata.version("deepeval") != "4.3.7":
        parser.error("This audit/probe requires installed DeepEval 4.3.7")
    plan = dict(role=args.role, adapter=args.adapter, model=args.model, cap=args.cap,
                fixture_sha256=manifest(), deepeval="4.3.7", live=args.live, runtime=settings.model_dump(),
                model_profile=str(args.models), runtime_profile=str(args.runtime),
                config_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.models, args.runtime)})
    plan["versions"] = {name: importlib.metadata.version(name) for name in
                        ("openai", "langchain-openai", "httpx", "langchain-qdrant")}
    plan["harness_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if not args.live:
        print(json.dumps(plan, indent=2))
        return
    # Force independent LLM-only calls, no retry multiplier or telemetry.
    os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"
    os.environ["DEEPEVAL_EVAL_MODE"] = "llm"
    os.environ["DEEPEVAL_RETRY_MAX_ATTEMPTS"] = "1"
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    args.output.open("x").close()
    ledger = Ledger(args.output, args.model, args.role, args.cap, settings.min_interval_seconds)
    ledger.write(event="plan", **plan)
    try:
        asyncio.run(run(args, ledger))
    except ProbeStopped as exc:
        ledger.write(event="stopped", reason=str(exc), dispatched=ledger.count)
    finally:
        ledger.write(event="total", dispatched=ledger.count)


if __name__ == "__main__":
    main()
