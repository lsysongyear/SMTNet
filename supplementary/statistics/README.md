# Paired comparisons of test Macro_Acc

From the repository root, with Python 3 and SciPy installed, run:

```bash
python supplementary/statistics/paired_tests.py --output recomputed_tests.csv
```

`unit_scores.csv` contains the test Macro_Acc (0 to 1) at the validation-selected checkpoint and decision threshold for each dataset, condition, and evaluation unit. The 100% scaling scores match the full-model scores for every unit. The script pairs scores by unit ID, checks the expected conditions and unit counts, and reproduces `paired_tests.csv`. No recordings, checkpoints, or cluster access are required for this calculation.

| Experiment | Condition A vs. condition B | Holm correction family |
| --- | --- | --- |
| Single ablation (Table 2) | Full model vs. each applicable single-module removal | Within dataset (3 contrasts, or 2 for LibriBrain) |
| Joint ablation | Full model vs. each applicable multi-module removal | Within dataset (4 contrasts, or 1 for LibriBrain) |
| Adjacent scaling (Figure 3) | Larger vs. preceding training fraction: 5%, 10%, 20%, 50%, 80%, 100% | Within dataset (5 contrasts) |
| Endpoint scaling (Figure 3) | 100% vs. 5% training data | Across the 4 datasets |

`brain_magic_speech_v7` is the full SMTNet. The spatial ablation (`no_subject_attn` or `no_spatial`) replaces the subject-indexed projection with one shared projection. The other single ablations, `no_short_conv` and `no_feature_encoder`, remove the multiscale convolution and BrainMagick block, respectively. Joint-ablation IDs combine these changes. Numeric condition IDs denote percentages of training recording duration; validation and test data remain fixed.

Each row of `paired_tests.csv` tests whether the mean paired difference A minus B is greater than zero (one-sided paired t test). Differences and unadjusted two-sided 95% confidence limits are in percentage points. The output reports the number of pairs, degrees of freedom, t statistic, raw one-sided p value, Holm-adjusted p value, and correction family.

The tests are post hoc. PKU-EEG, SparrKULee, and SMN4Lang pair 25, 23, and 12 evaluation subjects, respectively; effects are conditional on the shared fitted models and splits. The SparrKULee story split was selected after comparing candidate test scores, so its comparisons are exploratory. LibriBrain pairs five split seeds (42 through 46) for one participant; their trials can overlap. Its nominal p values describe variation across those splits, not population-level significance.
