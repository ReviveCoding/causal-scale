from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from causal_scale.policy.engine import capacity_policy
from causal_scale.spark.policy import exact_capacity_policy
from causal_scale.spark.session import create_session


@pytest.mark.spark
def test_pandas_spark_policy_parity(tmp_path) -> None:
    pytest.importorskip("pyspark")
    frame = pd.DataFrame(
        {
            "source_row_id": np.arange(100, dtype=np.int64),
            "score": np.repeat(np.arange(10), 10).astype(float),
        }
    )
    reference = capacity_policy(
        frame.score.to_numpy(), 0.2, tie_key=frame.source_row_id.to_numpy(), positive_only=False
    ).membership
    spark = create_session("local[2]", "causal-scale-test")
    try:
        actual = (
            exact_capacity_policy(spark.createDataFrame(frame), 0.2, positive_only=False)
            .orderBy("source_row_id")
            .select("policy")
            .toPandas()
            .policy.to_numpy()
        )
    finally:
        spark.stop()
    np.testing.assert_array_equal(actual, reference)


@pytest.mark.spark
def test_spark_and_local_aipw_extreme_propensity() -> None:
    pytest.importorskip("pyspark")
    from causal_scale.evaluation.aipw import aipw_policy_scores
    from causal_scale.spark.aipw import with_aipw_score

    spark = create_session("local[2]", "causal-scale-aipw")
    try:
        data = spark.createDataFrame(
            [(1.0, 1, 1, 0.0, 0.0), (1.0, 0, 1, 0.0, 0.0)],
            ["visit", "treatment", "policy", "mu0", "mu1"],
        )
        for propensity in (0.01, 0.99):
            actual = with_aipw_score(data, propensity).orderBy("treatment").collect()
            expected = aipw_policy_scores(
                np.ones(2), np.array([0, 1]), np.ones(2), np.zeros(2), np.zeros(2), propensity
            )
            np.testing.assert_allclose([row.aipw_score for row in actual], expected)
    finally:
        spark.stop()
