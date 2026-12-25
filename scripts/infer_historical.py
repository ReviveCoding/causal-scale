"""Evaluate the frozen historical E7 and C3 scores on one CSV cohort."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from causal_scale.models.historical_adapter import HistoricalPortfolioAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path(".reference/ORBIT-Causal"))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--csv", type=Path)
    group.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cols = [f"f{i}" for i in range(12)]
    frame = (
        pd.read_csv(args.csv, usecols=cols, dtype=float)[cols]
        if args.csv
        else pd.DataFrame(np.arange(120).reshape(10, 12) / 120, columns=cols)
    )
    if frame.empty or not np.isfinite(frame.to_numpy()).all():
        parser.error("Expected finite, nonempty f0 through f11")
    model = HistoricalPortfolioAdapter(args.reference)
    scores = pd.DataFrame({k: model.predict_effect(k, frame) for k in ("HIST_E7", "HIST_C3")})
    if args.smoke:
        np.testing.assert_allclose(
            scores.iloc[0], [0.08731751549851834, 0.10130173821883733], atol=1e-9
        )
    scores.to_csv(sys.stdout, index_label="row_id")


if __name__ == "__main__":
    main()
