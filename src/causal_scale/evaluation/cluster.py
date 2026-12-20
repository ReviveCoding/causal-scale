"""Cluster inference shared by the evaluation API and the prospective runner."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def cluster_normal_inference(values: np.ndarray, clusters: np.ndarray) -> dict[str, float]:
    """Cluster-robust normal interval for predeclared secondary comparisons."""
    x = np.asarray(values, dtype=float)
    groups = np.asarray(clusters, dtype=object)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or groups.shape != x.shape:
        raise ValueError("Expected aligned, nonempty vectors and finite observations")
    codes, uniques = pd.factorize(groups, sort=True)
    if (
        np.any(codes < 0)
        or len(uniques) < 2
        or any(isinstance(g, (float, np.floating)) and not np.isfinite(g) for g in uniques)
    ):
        raise ValueError("At least two nonmissing finite clusters are required")
    counts = np.bincount(codes, minlength=len(uniques)).astype(float)
    sums = np.bincount(codes, weights=x, minlength=len(uniques))
    # Separate reductions can create spurious residuals for a constant effect.
    means = sums / counts
    if np.all(x == x[0]):
        estimate = float(x[0])
        residual_sums = np.zeros_like(counts)
    elif np.all(means == means[0]):
        estimate = float(means[0])
        residual_sums = np.zeros_like(counts)
    else:
        estimate = float(x.mean())
        residual_sums = sums - estimate * counts
    standard_error = float(
        np.sqrt(len(uniques) / (len(uniques) - 1) * np.dot(residual_sums, residual_sums)) / len(x)
    )
    if not np.isfinite([estimate, standard_error]).all():
        raise ValueError("Non-finite cluster estimate or standard error")
    # A collapsed sampling distribution cannot support a normal test.
    degenerate = standard_error == 0.0
    p_value = 1.0 if degenerate else float(2 * norm.sf(abs(estimate / standard_error)))
    return {
        "point_estimate": estimate,
        "CI_lower": estimate - 1.959963984540054 * standard_error,
        "CI_upper": estimate + 1.959963984540054 * standard_error,
        "standard_error": standard_error,
        "p_value_two_sided": p_value,
        "degenerate": degenerate,
        "cluster_count": len(uniques),
    }
