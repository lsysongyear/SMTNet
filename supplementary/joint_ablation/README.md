# Joint module ablations

This supplement evaluates combinations of the three SMTNet module removals using the paper's native dataset loaders, loss, optimizer, checkpoint selection and validation thresholding. The public training entry points are in the four dataset projects of this repository. The supplement registers new model names in separate working copies; it does not change the baseline implementations.

| Variant | Subject-specific projection | Multi-scale convolution branch | BrainMagick encoder branch |
| --- | --- | --- | --- |
| `no_spatial_multiscale` | Shared | Removed | Retained |
| `no_spatial_brainmagick` | Shared | Retained | Removed |
| `no_multiscale_brainmagick` | Retained | Removed | Removed |
| `no_spatial_multiscale_brainmagick` | Shared | Removed | Removed |

“Shared” means that every participant uses the same learnable projection, not that the input projection is deleted. When both temporal branches are removed, the native decoder receives the projected signal directly. LibriBrain contains one participant; only the removal of both temporal branches defines a distinct joint ablation there.

## Training

Use the dataset preparation and Python environments described in the repository README. From the repository root on Linux, set the recording and label locations in each native `configs/speech/my_run/config.yaml` before preparation. Use a new absolute working path on shared storage; training is submitted through Slurm.

```bash
export WORK_DIR=/path/to/new/joint-work
export PYTHON="$(command -v python)"
"$PYTHON" supplementary/joint_ablation/prepare.py --work-dir "$WORK_DIR"
sbatch --export=ALL supplementary/joint_ablation/train.slurm
```

Add your GPU partition and account options to `sbatch` if required. Jobs 0–3, 4–7 and 8–11 evaluate the four variants in table order on PKU-EEG (split 545), SparrKULee (84) and SMN4Lang (5), respectively, all with model seed 1. Jobs 12–16 evaluate LibriBrain splits 42–46 with model seed 42. SparrKULee uses the shared validation story `audiobook-5-1` and test story `audiobook-5-3` for all 23 participants.

`protocols.json` records the native model options, optimization and validation settings, command-line arguments and protocol fingerprint for each split. Before loading the training data, the runner compares the effective configuration against the corresponding paper run, including its generated split and model options. Recording and label root paths are omitted from this comparison so the datasets can be relocated. To check the split without training, append `--preflight` after the Slurm script name. The training array must be submitted without this option.

## Test results

[summary.csv](summary.csv) contains the mean and population standard deviation for test Macro_Acc and Macro-F1 in all 13 dataset/variant combinations. Means are percentages and standard deviations are percentage points. [paired_macro_acc.csv](paired_macro_acc.csv) gives the full and ablated scores as fractions and their difference in percentage points for each of 245 evaluation-unit/variant pairs. On PKU-EEG, SparrKULee and SMN4Lang a unit is a participant (25, 23 and 12, respectively); on LibriBrain it is a split of the single participant (5 splits).

Each job recalculates Macro_Acc and Macro-F1 from the held-out binary predictions and checks them against the native evaluation log. Results are written to `$WORK_DIR/results/<dataset>/<variant>/split_<seed>/units.csv`. After all array tasks have finished, aggregate the per-unit scores:

```bash
"$PYTHON" supplementary/joint_ablation/summarize.py \
  --work-dir "$WORK_DIR" --output "$WORK_DIR/summary.csv"
```
