from __future__ import annotations

import numpy as np

from causal_scale.baselines.random_policy import stable_random_scores
from causal_scale.policy.engine import capacity_policy


def test_numeric_tie_keys_do_not_sort_lexicographically() -> None:
    scores = np.ones(3)
    policy = capacity_policy(scores, 2 / 3, tie_key=np.array([10, 2, 3]), positive_only=False)
    np.testing.assert_array_equal(policy.membership, [0, 1, 1])


def test_historical_position_matches_stable_position_order() -> None:
    scores = np.array([1.0, 1.0, 0.2, -1.0])
    policy = capacity_policy(scores, 0.5, historical_position=np.arange(4))
    np.testing.assert_array_equal(policy.membership, [1, 1, 0, 0])


def test_random_policy_is_deterministic_and_id_keyed() -> None:
    ids = np.array([9, 1, 100], dtype=np.int64)
    first = stable_random_scores(ids, 7)
    second = stable_random_scores(ids, 7)
    np.testing.assert_array_equal(first, second)
    assert len(np.unique(first)) == len(first)


def test_reusable_rank_matches_capacity_cutoffs_with_position_ties():
    from causal_scale.policy.engine import rank_policy

    scores = np.array([0.2, 0.2, -0.3, 0, 0.8, 0.2])
    keys = np.array([10, 2, 1, 9, 7, 3])
    for positive in (True, False):
        result = rank_policy(scores, tie_key=keys, positive_only=positive)
        for capacity in (0.05, 0.1, 0.2, 0.5, 1.0):
            order = sorted(range(len(keys)), key=lambda i: (-scores[i], keys[i]))
            expected = np.zeros(len(scores), dtype=np.int8)
            for i in order[: int(len(keys) * capacity)]:
                expected[i] = not positive or scores[i] > 0
            np.testing.assert_array_equal(result.membership(capacity), expected)
