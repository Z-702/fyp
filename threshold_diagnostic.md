# Threshold diagnostic: Spatial Adapter / Cross experiment

Source: `learn2reg@121.48.163.93:/data05/learn2reg/tanjiaxue/fyp/result/ALS_spatial_adapter_v1_20261108_214946/`

No retraining, checkpoint changes, or remote writes. All results below are arithmetic means over five outer folds. For each fold, select a threshold exclusively using the saved selected checkpoint's `best_inner_predictions.csv`, then apply it to the matching `outer_test_predictions.csv`. Primary selection maximizes inner balanced accuracy; ties choose the threshold closest to 0.5, then the higher threshold. Candidates are midpoints of distinct inner scores plus 0, 0.5, and 1. Secondary F1 selection maximizes inner ALS F1; ties prefer specificity, proximity to 0.5, then higher threshold.

Verified: inner/outer subject IDs are disjoint within every fold; outer IDs cover 223 unique subjects per arm; saved inner and outer checkpoint epochs match; recomputed default F1 matches saved metrics for every arm/fold.

## Cross baseline

| Metric | Default 0.5 | Inner balanced-accuracy threshold | Inner F1 threshold |
|---|---:|---:|---:|
| ALS F1 | 0.4001 | 0.5253 | 0.5934 |
| ALS recall | 36.48% | 52.67% | 71.38% |
| Normal specificity | 79.23% | 63.60% | 44.43% |
| Balanced accuracy | 57.85% | 58.13% | 57.91% |
| Accuracy | 59.65% | 58.75% | 56.94% |
| ROC-AUC | 0.6275 | 0.6275 | 0.6275 |

Changing the classification threshold does not change scores or AUC. F1 is threshold-sensitive here, but overall balanced accuracy barely improves. This is not evidence of improved representation learning.

## All arms: primary threshold rule

| Arm | Default F1 | Adjusted F1 | Default balanced accuracy | Adjusted balanced accuracy |
|---|---:|---:|---:|---:|
| Cross baseline | 0.4001 | 0.5253 | 57.85% | 58.13% |
| Cross + pool4 | 0.4210 | 0.5281 | 57.58% | 57.70% |
| Cross + pool2 | 0.3612 | 0.4826 | 52.44% | 54.61% |
| Cross + pool8 | 0.3973 | 0.5324 | 53.49% | 57.08% |

## Baseline fold 1 (zero-based)

Selected checkpoint: epoch 5. Outer AUC: 0.6230. Normal ALS-score range: 0.04160–0.04892; ALS range: 0.04266–0.05217. All scores are below 0.5 and the distributions overlap substantially.

Inner balanced-accuracy selection chooses threshold 0.0444007162. Outer confusion matrix changes from `[[24,0],[21,0]]` to `[[9,15],[6,15]]` (rows true Normal/ALS; columns predicted Normal/ALS). ALS F1 increases from 0 to 0.5882; recall reaches 71.43%, specificity falls to 37.50%. This threshold belongs to this fold/checkpoint and must not be applied globally.

As a sanity check, predicting ALS for everyone yields mean ALS F1 0.6276, recall 100%, specificity 0%, and balanced accuracy 50%. F1 alone can reward an unhelpful operating point.

## Limits

This is an exploratory diagnostic: these outer folds and results had already been examined. Internal validation selected checkpoints and now thresholds on small samples; the thresholds may be unstable. Do not select among threshold objectives based on the displayed outer results or claim independent test performance. The diagnostic supports a contribution from the decision threshold; it does not establish probability calibration failure as the sole cause or remove the model's limited discrimination.

Files: `threshold_diagnostic.json` contains full metrics, per-fold thresholds, score ranges, and prediction-file SHA256 hashes. `threshold_diagnostic.py` is the read-only analysis script intended to run on the source server.
