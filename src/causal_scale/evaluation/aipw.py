from __future__ import annotations

import numpy as np


def dr_effect_score(
    outcome: np.ndarray,
    treatment: np.ndarray,
    mu0: np.ndarray,
    mu1: np.ndarray,
    propensity: float | np.ndarray,
) -> np.ndarray:
    """Compute the doubly robust treatment effect score for each observation."""
    observed_outcome, observed_treatment, control_mean, treated_mean = (
        np.asarray(value, dtype=float) for value in (outcome, treatment, mu0, mu1)
    )
    if not observed_outcome.size or any(
        v.ndim != 1 or v.shape != observed_outcome.shape or not np.isfinite(v).all()
        for v in (observed_outcome, observed_treatment, control_mean, treated_mean)
    ):
        raise ValueError("AIPW inputs must be finite nonempty aligned vectors")
    if not np.isin(observed_treatment, [0, 1]).all():
        raise ValueError("treatment must be binary")
    treatment_probability = np.asarray(propensity, dtype=float)
    if (
        treatment_probability.shape not in ((), observed_outcome.shape)
        or not np.isfinite(treatment_probability).all()
        or (treatment_probability <= 0).any()
        or (treatment_probability >= 1).any()
    ):
        raise ValueError("propensity must be in (0,1)")
    # Match Spark: keep the supplied assignment probabilities without clipping.
    scores = (
        treated_mean
        - control_mean
        + observed_treatment * (observed_outcome - treated_mean) / treatment_probability
        - (1 - observed_treatment) * (observed_outcome - control_mean) / (1 - treatment_probability)
    )
    if not np.isfinite(scores).all():
        raise ValueError("AIPW scores must be finite")
    return scores


def aipw_policy_scores(
    outcome: np.ndarray,
    treatment: np.ndarray,
    policy: np.ndarray,
    mu0: np.ndarray,
    mu1: np.ndarray,
    propensity: float | np.ndarray,
) -> np.ndarray:
    """Return per-observation AIPW gains over a no-treatment policy."""
    effect = dr_effect_score(outcome, treatment, mu0, mu1, propensity)
    action = np.asarray(policy, dtype=float)
    if action.shape != effect.shape or not np.isin(action, [0, 1]).all():
        raise ValueError("policy must be a binary vector aligned with outcomes")
    return action * effect


def aipw_policy_value(*args: np.ndarray | float) -> float:
    return float(np.mean(aipw_policy_scores(*args)))  # type: ignore[arg-type]
