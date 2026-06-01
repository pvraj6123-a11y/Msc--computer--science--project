"""
generate_comparison.py
----------------------
Reads logs/training_results.json and produces the model comparison chart.
Run after all three training scripts have completed.

    python generate_comparison.py
"""

import os
import sys
import json

sys.path.insert(0, os.path.dirname(__file__))
from utils.evaluation import plot_model_comparison, save_results_log

LOG_PATH = os.path.join(os.path.dirname(__file__), "logs", "training_results.json")


def main():
    if not os.path.exists(LOG_PATH):
        print(f"[Comparison] Log file not found: {LOG_PATH}")
        print("  Run train_ml.py, train_lstm.py, and train_bert.py first.")
        return

    with open(LOG_PATH) as f:
        results = json.load(f)

    if not results:
        print("[Comparison] No results found in log file.")
        return

    print(f"[Comparison] Models in log: {list(results.keys())}")
    plot_model_comparison(results, save=True)
    print("[Comparison] Done! Check static/figures/model_comparison.png")


if __name__ == "__main__":
    main()
