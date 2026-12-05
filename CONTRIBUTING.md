# Contributing

Contributions that improve clarity, add clean evaluation patterns, or fix bugs are welcome!

## Guidelines

1. **Keep examples small and focused:** Each script in `examples/` should teach one concept group and remain easy to read in a few minutes.
2. **Separate ground truth from code:** Add or refine test cases in `data/goldens.json` rather than hardcoding them in scripts.
3. **Never weaken safety gates:** Deterministic red-flag tests in `tests/test_safety_gate.py` must stay at `threshold=1.0` and run with zero API cost.
4. **Verify before opening a PR:**
   ```bash
   uv run python -m py_compile coach/*.py eval_lib/*.py examples/*.py tests/*.py
   uv run pytest tests/test_safety_gate.py -v
   ```
