# 03 — Standalone Async vs. Jupyter (`nest_asyncio` & Python 3.14)

## Why Notebooks Stall on Python 3.14

Jupyter kernels run an active `asyncio` event loop. DeepEval's `evaluate()` and `assert_test()` default to `run_async=True`, which historically relied on `nest_asyncio.apply()` inside notebooks.

On **Python 3.14**, `nest_asyncio` conflicts with `anyio` cancel scopes used by modern HTTP/LLM clients (`RuntimeError: Attempted to exit a cancel scope…`), leaving the kernel loop wedged so subsequent cells hang indefinitely.

## How to Handle Both Environments

| Environment | Recommended Pattern |
| --- | --- |
| **Inside Jupyter (Python 3.14)** | Remove `nest_asyncio.apply()`, pass `async_config=AsyncConfig(run_async=False)` to `evaluate()`, and `run_async=False` to `assert_test()`. |
| **Standalone Python scripts (this repo)** | Do **not** install or import `nest_asyncio`. No pre-existing event loop exists, so DeepEval's native async mode works cleanly. |

## Bounding Concurrency

DeepEval's default `AsyncConfig(run_async=True, max_concurrent=20)` can overwhelm shared or rate-limited API proxies. Every script in `examples/` defaults to **`max_concurrent=4`** and exposes `--sync` for deterministic sequential debugging.
