"""Run existing example workflows with explicit provider/model dependencies.

Preview (no credentials or requests):
    uv run python scripts/provider_examples.py --examples 01 02 03 04 05
Execute with .env credentials and one shared request budget:
    uv run python scripts/provider_examples.py --examples 01 02 03 04 05 \
        --output reports/raw/nemo-examples --live
Change models and operations independently using --models and --runtime.
Pass original example options after -- when running one example only.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval_lib.harness_config import (
    DEFAULT_MODELS, DEFAULT_EXAMPLE_RUNTIME, DEFAULT_SCENARIOS,
    default_models_path, load_models, load_runtime, load_scenarios,
)


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@contextmanager
def command_line(arguments):
    previous = sys.argv
    sys.argv = arguments
    try:
        yield
    finally:
        sys.argv = previous


def bind_example(example, definition, runtime, output, original_args):
    """Load the original workflow and supply its explicitly configurable dependencies.

    No SDK or library is globally monkeypatched. Original source files and
    fixtures are reused; only the loaded entrypoint's dependency names change.
    """
    path = ROOT / definition["source"]
    name = f"provider_example_{example}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)

    module.ensure_api_key = lambda: None  # Each role validates its own configured key before construction.
    module.CoachJudge = runtime.judge
    module.build_judge = runtime.judge
    if "coach" in runtime.profile.roles:
        module.AGENT_MODEL = runtime.profile.roles["coach"].model
    if "embedding" in runtime.profile.roles:
        module.EMBED_MODEL = runtime.profile.roles["embedding"].model
    module.JUDGE_MODEL = runtime.profile.roles.get("judge").model if "judge" in runtime.profile.roles else None
    module.build_knowledge_base = runtime.build_knowledge_base
    module.build_coach_trace = runtime.build_coach
    module.ChatOpenAI = runtime.chat
    module.build_chat_llm = runtime.chat

    def no_implicit_decision_backend(*args, **kwargs):
        raise ValueError("Jev is a separate typed decision backend; this profile runs example 04 --only dag")
    module.build_system_one_model = no_implicit_decision_backend

    from deepeval.metrics import ToolCorrectnessMetric, TaskCompletionMetric, ArgumentCorrectnessMetric

    def tools_metric(**kwargs):
        return ToolCorrectnessMetric(model=runtime.judge(), eval_mode="llm", **kwargs)

    def trajectory(judge, *, run_async=True):
        # Keep the original domain metrics, but eliminate an implicit default
        # provider even for the code-only ToolCorrectness configuration.
        return [("TaskCompletion", TaskCompletionMetric(model=judge, async_mode=run_async)),
                ("ToolCorrectness", tools_metric(async_mode=run_async)),
                ("ArgumentCorrectness", ArgumentCorrectnessMetric(model=judge, async_mode=run_async))]

    module.ToolCorrectnessMetric = tools_metric
    module.build_trajectory_metrics = trajectory
    observed_errors = []
    if hasattr(module, "print_table"):
        original_print = module.print_table

        def print_table(rows, *args, **kwargs):
            runtime.budget.write("table", rows=rows, title=kwargs.get("title"))
            if any(str(value).startswith("ERROR") for row in rows for value in row.values()):
                observed_errors.append("Example reported a metric error in its result table")
            return original_print(rows, *args, **kwargs)
        module.print_table = print_table

    if hasattr(module, "evaluate"):
        from deepeval.evaluate import CacheConfig
        original_evaluate = module.evaluate

        def evaluate(*args, **kwargs):
            kwargs["cache_config"] = CacheConfig(use_cache=False, write_cache=False)
            loop = None
            existing = set()
            if getattr(kwargs.get("async_config"), "run_async", False):
                from deepeval.utils import get_or_create_event_loop
                loop = get_or_create_event_loop()
                existing = asyncio.all_tasks(loop)
            try:
                result = original_evaluate(*args, **kwargs)
            except BaseException:
                # DeepEval's sync evaluate() owns run_until_complete. A hard
                # budget stop can leave its sibling tasks pending; drain only
                # tasks this invocation introduced, on their original loop.
                if loop is not None and not loop.is_closed() and not loop.is_running():
                    async def drain():
                        pending = asyncio.all_tasks(loop) - existing - {asyncio.current_task()}
                        for task in pending:
                            task.cancel()
                        if pending:
                            await asyncio.gather(*pending, return_exceptions=True)
                    loop.run_until_complete(drain())
                raise
            for case in getattr(result, "test_results", []):
                for metric in getattr(case, "metrics_data", []) or []:
                    runtime.budget.write("metric_result", case=getattr(case, "name", None),
                        metric=metric.name, score=metric.score, reason=metric.reason, error=metric.error)
                    if metric.error:
                        observed_errors.append(metric.error)
            return result
        module.evaluate = evaluate

    arguments = list(original_args)
    if runtime.settings.execution == "sync" and "--sync" not in arguments:
        arguments.append("--sync")
    if example == "04" and "--only" not in arguments:
        arguments += ["--only", "dag"]
    if example in ("03", "standalone") and "--output" not in arguments:
        arguments += ["--output", str(output / f"example-{example}")]
    return module, arguments, observed_errors


def main(default_example=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", type=Path, default=None,
                        help="Model profile JSON (default: EVAL_MODELS_PROFILE or config/models/openrouter-free.json)")
    parser.add_argument("--runtime", type=Path, default=DEFAULT_EXAMPLE_RUNTIME)
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS)
    parser.add_argument("--examples", nargs="+", default=[default_example] if default_example else ["01", "02", "03", "04", "05"])
    parser.add_argument("--cap", type=int, help="Override the shared total request cap")
    parser.add_argument("--per-example-cap", type=int, help="Override each example's request cap")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output directory (default: reports/raw/<profile>-<utc-timestamp>)")
    parser.add_argument("--storage-root", type=Path, default=ROOT / ".deepeval/provider-qdrant")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("example_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.models is None:
        args.models = default_models_path()
    models = load_models(args.models)
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        args.output = ROOT / "reports" / "raw" / f"{models.name}-{stamp}"
    settings = load_runtime(args.runtime)
    updates = {}
    if args.cap is not None:
        updates["max_requests"] = args.cap
    if args.per_example_cap is not None:
        updates["max_requests_per_example"] = args.per_example_cap
    settings = type(settings).model_validate({**settings.model_dump(), **updates})
    scenarios = load_scenarios(args.scenarios)
    unknown = set(args.examples) - scenarios.keys()
    if unknown:
        parser.error(f"Unknown examples: {sorted(unknown)}")
    original_args = args.example_args[1:] if args.example_args[:1] == ["--"] else args.example_args
    if original_args and len(args.examples) != 1:
        parser.error("Original example arguments require exactly one selected example")
    if importlib.metadata.version("deepeval") != "4.3.7":
        parser.error("This harness is audited against installed DeepEval 4.3.7")
    role_issues = []
    for role in sorted({r for example in args.examples for r in scenarios[example]["roles"]}):
        try:
            models.require(role)
        except ValueError as exc:
            role_issues.append(str(exc))
    plan = {"models": models.model_dump(), "runtime": settings.model_dump(), "live": args.live,
        "examples": args.examples, "original_arguments": original_args,
        "execution_note": "Original workflows with explicit dependency injection; example 04 defaults to DAG only",
        "configuration_issues": role_issues,
        "sha256": {str(p): fingerprint(p) for p in (args.models, args.runtime, args.scenarios, Path(__file__))},
        "fixture_sha256": {p.name: fingerprint(p) for p in sorted((ROOT / "data").glob("*")) if p.is_file()},
        "source_sha256": {scenarios[e]["source"]: fingerprint(ROOT / scenarios[e]["source"]) for e in args.examples}}
    if not args.live:
        print(json.dumps(plan, indent=2))
        return
    if role_issues:
        parser.error("; ".join(role_issues))

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
    os.environ.update(DEEPEVAL_DISABLE_DOTENV="1", DEEPEVAL_TELEMETRY_OPT_OUT="YES",
        DEEPEVAL_EVAL_MODE="llm", DEEPEVAL_RETRY_MAX_ATTEMPTS="1", LANGSMITH_TRACING="false",
        LANGCHAIN_TRACING_V2="false")
    from eval_lib.harness_runtime import RequestBudget, ProviderRuntime, HarnessStopped
    args.output.mkdir(parents=True, exist_ok=True)
    ledger_path = args.output / "requests.jsonl"
    ledger_path.open("x").close()
    budget = RequestBudget(ledger_path, models, settings)
    budget.write("plan", **plan)
    runtime = ProviderRuntime(models, settings, budget, storage_root=args.storage_root)
    results = []
    try:
        for example in args.examples:
            before = budget.count
            if budget.stopped or budget.count >= settings.max_requests:
                results.append({"example": example, "status": "not_run", "reason": "shared budget/terminal stop", "requests": 0})
                continue
            with budget.context(example=example):
                result = {"example": example, "status": "returned", "requests": 0}
                try:
                    module, arguments, errors = bind_example(example, scenarios[example], runtime, args.output, original_args)
                    with command_line([scenarios[example]["source"], *arguments]):
                        module.main()
                    if errors:
                        result.update(status="metric_errors", error_count=len(errors))
                except HarnessStopped as exc:
                    result.update(status="partial", reason=str(exc))
                except (Exception, BaseExceptionGroup) as exc:
                    # Provider messages can contain request details; retain the
                    # error class here and sanitized response metadata in JSONL.
                    def leaves(error):
                        if isinstance(error, BaseExceptionGroup):
                            return [leaf for child in error.exceptions for leaf in leaves(child)]
                        return [error]
                    causes = leaves(exc)
                    if any(isinstance(error, (KeyboardInterrupt, SystemExit)) for error in causes):
                        result.update(status="interrupted")
                        raise
                    result.update(status="partial" if any(isinstance(error, HarnessStopped) for error in causes) else "error",
                                  error_type=type(exc).__name__)
                finally:
                    result["requests"] = budget.count - before
                    results.append(result)
                    budget.write("example_result", **result)
    finally:
        try:
            runtime.close()
        finally:
            report = {"plan": plan, "results": results, "dispatched": budget.count,
                      "status_note": "returned means workflow returned; it is not a semantic pass or calibrated quality verdict"}
            (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
            budget.write("total", dispatched=budget.count)
            print(json.dumps({"results": results, "dispatched": budget.count, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
