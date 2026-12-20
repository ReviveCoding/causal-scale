from __future__ import annotations

import numpy as np

from causal_scale.evaluation.aipw import aipw_policy_scores, dr_effect_score
from causal_scale.evaluation.ipw import rct_ipw_incremental_scores


def test_dr_score_constant_truth_in_expectation() -> None:
    y = np.array([0, 1, 0, 1], dtype=float)
    t = np.array([0, 0, 1, 1])
    m0 = np.full(4, 0.5)
    m1 = np.full(4, 0.5)
    gamma = dr_effect_score(y, t, m0, m1, 0.5)
    assert abs(gamma.mean()) < 1e-12


def test_never_treat_has_zero_incremental_value() -> None:
    y = np.array([0, 1, 1, 0], dtype=float)
    t = np.array([0, 1, 0, 1])
    policy = np.zeros(4)
    m0 = np.full(4, 0.4)
    m1 = np.full(4, 0.6)
    np.testing.assert_array_equal(aipw_policy_scores(y, t, policy, m0, m1, 0.5), np.zeros(4))
    np.testing.assert_array_equal(rct_ipw_incremental_scores(y, t, policy, 0.5), np.zeros(4))


def test_propensity_edges_block() -> None:
    inputs = (np.ones(2), np.array([0, 1]), np.ones(2), np.zeros(2), np.ones(2))
    for propensity in (0.0, 1.0):
        try:
            dr_effect_score(*inputs[:2], inputs[3], inputs[4], propensity)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid propensity admitted")


def test_degenerate_secondary_comparison_cannot_pass_holm() -> None:
    from causal_scale.evaluation.cluster import cluster_normal_inference
    from causal_scale.evaluation.multiple_testing import holm

    groups = np.array([0, 0, 1, 1])
    result = cluster_normal_inference(np.zeros(4), groups)
    assert result["degenerate"] and result["cluster_count"] == 2
    assert not holm({"identity": result["p_value_two_sided"]})["identity"]["reject"]
    for bad in (np.zeros(4), groups[:2], np.array([0, 1, 2, np.nan])):
        with np.testing.assert_raises(ValueError):
            cluster_normal_inference(np.zeros(4), bad)
    with np.testing.assert_raises(ValueError):
        cluster_normal_inference(np.array([0, 0, 1, np.inf]), groups)


def test_equal_cluster_effects_resist_roundoff() -> None:
    from causal_scale.evaluation.cluster import cluster_normal_inference
    from causal_scale.evaluation.multiple_testing import holm

    groups = np.repeat(np.arange(3), 2)
    for values in (np.full(6, 0.1), np.tile([0.0, 0.2], 3)):
        result = cluster_normal_inference(values, groups)
        assert result["degenerate"] and result["standard_error"] == 0
        assert result["point_estimate"] == 0.1
        assert not holm({"constant": result["p_value_two_sided"]})["constant"]["reject"]

    uneven = cluster_normal_inference(np.full(106, -0.1), np.repeat([0, 1], [6, 100]))
    assert uneven["degenerate"] and uneven["p_value_two_sided"] == 1.0
    varying = cluster_normal_inference(np.repeat([0.1, 0.1 + 1e-12, 0.1], 2), groups)
    assert not varying["degenerate"] and varying["standard_error"] > 0


def test_aipw_uses_unclipped_propensities_and_prevents_broadcasts() -> None:
    y = np.ones(2)
    t = np.array([1, 0])
    policy = np.ones(2)
    mu = np.zeros(2)
    p = np.array([0.01, 0.99])
    expected = [100, -100]
    np.testing.assert_allclose(aipw_policy_scores(y, t, policy, mu, mu, p), expected)
    np.testing.assert_allclose(dr_effect_score(y, t, mu, mu, p), expected)
    for bad in (-0.5, 1, np.inf, np.nan, p[:1], p[:, None]):
        with np.testing.assert_raises(ValueError):
            aipw_policy_scores(y, t, policy, mu, mu, bad)
    for j in range(5):
        values = [y, t, policy, mu, mu]
        values[j] = values[j][:, None]
        with np.testing.assert_raises(ValueError):
            aipw_policy_scores(*values, p)
