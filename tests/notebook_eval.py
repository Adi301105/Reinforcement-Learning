"""Re-export of the notebook's verbatim evaluate_agent, which now lives in src/notebook_eval.py
(so src.run_eval can import it). tests/test_train.py and tests/test_final.py check it against the
notebook cell."""

from src.notebook_eval import evaluate_agent  # noqa: F401
