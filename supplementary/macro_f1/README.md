# Test Macro-F1

[summary.csv](summary.csv) reports test Macro-F1 for 76 dataset/condition entries.
[per_unit.csv](per_unit.csv) contains the corresponding 1,280 scores (fractions from 0 to 1).
The unit is a subject for PKU-EEG (25), SparrKULee (23), and SMN4Lang (12), and a
data split for LibriBrain (seeds 42 through 46).

| Experiment in CSV | Conditions across datasets | Per-unit rows |
| --- | ---: | ---: |
| `baseline` | 24 | 390 |
| `ablation` | 15 | 255 |
| `scaling` | 24 | 390 |
| [`joint_ablation`](../joint_ablation/) | 13 | 245 |

The baseline SMTNet, ablation Full Model and 100% scaling scores are retained in
their respective sections for comparison; they are not additional independent
observations. Scaling condition labels are percentages of training data.
LibriBrain does not use the subject-indexed spatial projection, so its ablations
exclude variants that remove this component.

## Metric and aggregation

For each evaluation unit, use the predictions at the checkpoint and decision
threshold selected by the original validation protocol. With test confusion
counts TN, FP, FN and TP, binary Macro-F1 is
`(2*TN/(2*TN+FP+FN) + 2*TP/(2*TP+FP+FN))/2`; a term with a zero denominator
contributes zero. This averages both classes equally. We then average the
per-unit scores with equal weights, rather than pooling frames across units.
`macro_f1_mean_pct` is the mean in percent; `macro_f1_population_sd_pp` is the
population standard deviation across the same units, in percentage points
(divisor `n`).

## Reproduce

From this directory, regenerate the summary with Python 3 (standard library):

```sh
python macro_f1.py summarize per_unit.csv rebuilt_summary.csv
```

To compute scores after running the released experiments:

1. Create a CSV listing the **selected evaluation directories**, not a directory
   containing several exploratory runs. The header is
   `dataset,experiment,condition,run_dir,split_seed`. Use the first three fields
   exactly as in [summary.csv](summary.csv) to reproduce its grouping. Paths are
   relative to this CSV. For LibriBrain, supply one row for each split and
   specify its actual split seed (not the model seed); for other datasets, use
   one row per condition and leave the last field blank.
2. For multi-subject comparisons, point `run_dir` to the parent of
   `sub-*/pretrain_eval/`; for multi-subject scaling, use the parent of
   `per_subject/`. For LibriBrain, use the run directory containing the final
   `test_log.json` or, for joint ablation, `test_results.npz`. For new joint
   runs, use the native trainer output under the [joint experiment](../joint_ablation/).
3. Run:

```sh
python macro_f1.py discover runs.csv artifacts.csv
python macro_f1.py extract artifacts.csv new_per_unit.csv
python macro_f1.py summarize new_per_unit.csv new_summary.csv
```

For example, a PKU-EEG run entry can look like
`PKU-EEG,baseline,SMTNet,outputs/pku_full,` if
`outputs/pku_full/sub-01/pretrain_eval/test_log.json` exists for subject 01.
For a different directory layout, supply the artifact CSV directly with header
`dataset,experiment,condition,unit,file`; file paths are relative to that CSV.

For the original paper experiments, the extractor reads the native test JSON,
checks the recorded Macro-F1 against the average of the F1 values calculated
from class precision and recall, and returns the recorded score. For joint
ablations, it reads binary `targets` and `preds` from the native test NPZ and
recomputes Macro-F1 directly (requires NumPy). Neither path reselects a
checkpoint or fits a threshold on the test set. The summary step rejects
duplicate units and incomplete groups.
