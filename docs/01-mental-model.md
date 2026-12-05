# 01 — Mental Model: Framework Defaults vs. What You Own

DeepEval gives you the harness (`evaluate()`), dataset container (`EvaluationDataset`), and shipped metrics in an afternoon. The mistake teams make is treating the framework's defaults as domain decisions.

## What DeepEval Decides vs. What You Take Back

| DeepEval Default | Why It Can Mislead You | What You Own Instead |
| --- | --- | --- |
| Pass threshold = `0.5` | Passing half of medical red-flag checks is unsafe | Pin explicit thresholds (`1.0` for red-flag escalation, `0.8` for groundedness) |
| `FaithfulnessMetric` ignores uncontradicted claims | Invented advice (*"hang upside down"*) scores `1.00` because the guide never mentions it | Set `penalize_ambiguous_claims=True` |
| Unchecked LLM judge | A metric can fail to separate echo from oracle (or disagree with domain experts) | Bracket with echo/oracle first, then check agreement against hand-scored cases |
| Single overall average | `0.85` overall can hide a `0.00` red-flag slice | Attach `topic` / `should_escalate` metadata and slice before summarizing |
| Point estimate with no interval | On 8–12 cases, a 5-point jump is usually noise | Compute a 95% bootstrap CI (`eval_lib/reporting.py`) |

## The Golden Rule

> Never ship a number you can't defend on four axes: **unbiased ground truth**, a **calibrated judge**, a **failing-slice check**, and a **confidence interval**.
