"""Provider-configured equivalent of examples/03_multiturn_and_slices.py.

Preview: uv run python examples/providers/03_multiturn_and_slices.py
Live: add --live --output /tmp/provider-03
See examples/providers/README.md for profiles, budgets, and original options.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.provider_examples import main

if __name__ == "__main__":
    main(default_example="03")
