# ML fraud model results

Real metrics from `ledgerlens train` (code: `ledgerlens/fraud/`). All numbers are on the **test slice**: the last 25% of transactions in time order, never seen during training, stacking or threshold tuning.

## Synthetic data (300,000 transactions, seed 42)

Rows: train 180,000 / validation 45,000 / test 75,000. Test fraud rate: 1.12%. Training took 6.18 s.

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Accuracy | Flagged |
|---|---:|---:|---:|---:|---:|---:|---:|
| rules only (flag >= 0.5) | 0.6220 | 0.9494 | 0.4609 | 0.8205 | 0.5902 | 0.9872 | 1,497 |
| isolation forest (unsupervised) | 0.6703 | 0.9855 | 0.6859 | 0.7063 | 0.6960 | 0.9931 | 866 |
| gradient boosting | 0.9414 | 0.9990 | 0.9263 | 0.7919 | 0.8538 | 0.9970 | 719 |
| combined (stacked) | 0.9426 | 0.9990 | 0.9313 | 0.7895 | 0.8546 | 0.9970 | 713 |

**Why accuracy is misleading:** predicting *legit for everything* scores 98.88% accuracy while catching zero fraud. With ~1% positives, accuracy is dominated by the easy majority class. PR-AUC (area under the precision-recall curve) and precision/recall at the operating threshold measure what matters: how much fraud is caught, and how many good customers are bothered.

Class imbalance: gradient boosting was trained with and without balanced class weights; validation PR-AUC was 0.9030 (none) vs 0.9306 (balanced), so `balanced` was kept. Thresholds maximise F1 on the validation slice.

### Recall by fraud pattern (test slice)

| Pattern | Test cases | Rules only | Combined model |
|---|---:|---:|---:|
| `AMOUNT_SPIKE` | 206 | 0.549 | 0.291 |
| `IMPOSSIBLE_TRAVEL` | 164 | 1.000 | 1.000 |
| `ODD_HOURS_NEW_MCC` | 154 | 0.987 | 0.987 |
| `VELOCITY` | 317 | 0.823 | 0.909 |

### Most important features (permutation importance, drop in PR-AUC)

| Feature | Importance |
|---|---:|
| `mcc_idx` | 0.3903 |
| `rule_score` | 0.3098 |
| `log_amount_usd` | 0.0652 |
| `log_seconds_since_last` | 0.0514 |
| `rule_impossible_travel` | 0.0442 |
| `hour` | 0.0231 |
| `rule_odd_hours` | 0.0204 |
| `velocity_count` | 0.0123 |
| `log_history_len` | 0.0085 |
| `rule_amount_spike` | 0.0083 |

## Kaggle credit-card dataset

Not run: `data/raw/creditcard.csv` was not found. Download `creditcard.csv` from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud, place it in `data/raw/`, and re-run `ledgerlens train`.

## Caveat

The synthetic fraud patterns were designed with the same signals the features measure, so these scores are an upper bound on what to expect from real traffic. The Kaggle section (when run) is the realistic benchmark.
