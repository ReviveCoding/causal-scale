# Frozen E7 and C3 scores

CAUSAL-SCALE uses the same fitted portfolio as [ORBIT-Causal](https://github.com/ReviveCoding/ORBIT-Causal/releases/tag/weights-v0.3.9). The adapter checks SHA-256 `047dbfd1f0ae48418b0de15e6f5da299a5d6fb575ecf81790afacf7a0a5df004` before Joblib deserialization. Only load trusted files. The release carries the model and [Criteo attribution and usage terms](https://github.com/ReviveCoding/ORBIT-Causal/blob/main/THIRD_PARTY_NOTICES.md) for noncommercial research under CC BY-NC-SA 4.0.

## Score a cohort

In a fresh Python 3.12 environment at the repository root, install the model dependencies and check out the original class definitions. This revision contains the matching artifact. A separate download can replace the identical file under `.reference/ORBIT-Causal/artifacts/`.

```bash
git clone https://github.com/ReviveCoding/ORBIT-Causal.git .reference/ORBIT-Causal
git -C .reference/ORBIT-Causal checkout --detach c0247e9dd4919a8e65954237877f01129d68d25d
python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 scikit-learn==1.8.0 joblib==1.5.3 threadpoolctl==3.6.0
export PYTHONPATH=src OMP_NUM_THREADS=1
python scripts/infer_historical.py --smoke
python scripts/infer_historical.py --csv features.csv > scores.csv
```

Provide Criteo v2.1 pretreatment variables `f0` through `f11`. The script checks two reference scores on synthetic rows or returns both effect estimates in CSV order. Evaluating policy value also requires treatment, outcome and the original cohort definition.

## Check the reported comparison

The [prospective summary](tables/prospective_summary.csv) reports the 20% HISTORICAL_AIPW contrast. Subtract 0.0059089824 from 0.0063127390 and divide by 0.0059089824 for the relative change of 6.83%. The [audit](../evidence/prospective/final_audit.json) identifies the two million evaluation rows by digest and records both primary gates. These values come from a separate sample from the ORBIT-Causal holdout. The public files support score verification and aggregate checks. Recomputing the paired interval requires the sealed row-level evidence. The prospective evaluation remains closed.
