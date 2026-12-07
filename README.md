# SMTNet: Speech Detection from EEG and MEG

This repository contains the training, evaluation, and data-scaling code for
"Detecting the Onset and Offset of Neural Speech Processing from EEG/MEG
Recordings." SMTNet is implemented under the model key
`brain_magic_speech_v7`.

## Repository layout

| Dataset | Model comparison and ablation | Training-data scaling |
| --- | --- | --- |
| PKU-EEG | `VAD_pkueeg_final/` | `VAD_pkueeg_scaling/` |
| SparrKULee | `VAD_SparKULee/` | `VAD_SParKULee_scaling/` |
| SMN4Lang | `VAD_SEM4Lang/` | `VAD_SEM4Lang_scaling/` |
| LibriBrain | `VAD_MEG_NIPS/` | `VAD_MEG_NIPS_scaling/` |

Each model-comparison project has a `configs/speech/my_run/config.yaml`
data/training configuration, a `model_sweep.yaml` with the paper's model
parameters, a submission script, and a Slurm job file. Each scaling project
has `configs/scaling/config.yaml`, `train_scaling.py`,
`submit_scaling.sh`, `job_scaling.slurm`, and the `scaling/` package.
`paper_results.csv` and `scaling_results.csv` record the aggregate
values reported in the paper for comparison with generated results.

## Supplementary experiments

- [Joint ablations](supplementary/joint_ablation/): training code and test
  results for 13 combinations of dataset and ablation.
  The spatial ablation uses one shared projection across subjects.
- [Significance tests](supplementary/statistics/): paired one-sided t-tests
  on test Macro_Acc for the original and joint ablations and the
  training-duration comparisons, with Holm-adjusted p-values.
- [Macro-F1](supplementary/macro_f1/) reports the unweighted mean of the
  speech and silence F1 scores for each evaluation unit, then averages
  across subjects or LibriBrain splits. It includes the paper models,
  training-duration experiments, and joint ablations.

## Environment and data

Use Python 3.10 with PyTorch, PyTorch Lightning, MNE, NumPy, SciPy, PyYAML,
scikit-learn, and the dataset readers. The package versions used for the
LibriBrain project are recorded in `VAD_MEG_NIPS/environment.yml`. Audio
label extraction uses FFmpeg and [Silero VAD](https://github.com/snakers4/silero-vad).
Training jobs require a Slurm cluster with GPU nodes. Set `PYTHON` to the
Python executable available on the compute nodes.

The repository does not contain the datasets or generated signal arrays,
speech labels, and checkpoints. Obtain the four datasets under their
respective access terms. Set the `data_path` and `label_path` values in
the eight project configuration files to the corresponding prepared data
locations. For LibriBrain, configure the `data_path` entries for the
dataset's HDF5 recordings and event files. Adjust the `#SBATCH` resources
in the job files for the target cluster.

| Dataset | Signal preparation | Speech-label source |
| --- | --- | --- |
| PKU-EEG | `VAD_pkueeg_final/speech_code/utils.py` and `preprocess/ch_transform.py` | `VAD_pkueeg_final/Label_VAD/extract_vad_segments.py` |
| SparrKULee | `VAD_SparKULee/SparKULee/preprocess/extract_eeg_250hz_bp.py` | `VAD_SparKULee/Label_VAD/extract_sparkulee_vad_segments.py` |
| SMN4Lang | `VAD_SEM4Lang/SEM4Lang/preprocess_meg.py` | `VAD_SEM4Lang/Label_VAD/extract_vad_segments.py` |
| LibriBrain | `VAD_MEG_NIPS/speech_code/data_process.py` | Dataset event timestamps |

The preprocessing scripts accept data and output paths as arguments or
configuration variables. The corresponding configurations identify the
expected processed-file locations and dataset-specific preprocessing tags.

## Acquisition systems and signal preprocessing

The study used two electroencephalography (EEG) datasets and two magnetoencephalography (MEG) datasets. The table distinguishes the acquisition sampling rate from the sampling rate used by the model. Input dimensions are given as channels × time points per 12-second window.

| Dataset | Acquisition system and recording channels | Acquisition rate | Model input rate | Input dimensions |
| --- | --- | ---: | ---: | ---: |
| PKU-EEG | Days 1 and 2: NeuroScan SynAmps2, with 62 scalp EEG channels and 2 electrooculography (EOG) channels. Day 3: Neuracle NeuSen Wireless EEG/ERP, with 59 scalp EEG channels and 5 auxiliary channels. | 1,000 Hz | 250 Hz | 57 × 3,000 |
| SparrKULee | BioSemi ActiveTwo, with 64 active silver/silver chloride (Ag/AgCl) scalp electrodes. | 8,192 Hz | 250 Hz | 64 × 3,000 |
| SMN4Lang | Elekta-Neuromag TRIUX, a 306-channel whole-head MEG system at Peking University. | 1,000 Hz | 100 Hz | 204 × 1,200 |
| LibriBrain | MEGIN TRIUX Neo, with 102 magnetometers and 204 planar gradiometers at the University of Oxford. | 1,000 Hz | 100 Hz | 204 × 1,200 |

### EEG preprocessing

**PKU-EEG.** Flagged bad channels were interpolated. We then applied notch filters at 50, 100, and 150 Hz, band-pass filtered the signals at 1–80 Hz, downsampled them to 250 Hz, and re-referenced them to the average across scalp channels. To align the electrode layouts across recording systems, we selected the 57 scalp channels common to both systems and ordered them by electrode name. Each channel was z-scored across each story and again within each window.

**SparrKULee.** The EEG signals were band-pass filtered at 1–80 Hz and then downsampled to 250 Hz. All 64 scalp channels were retained and z-scored individually within each window.

### MEG preprocessing

**SMN4Lang.** We retained the 204 planar gradiometer channels, band-pass filtered the signals at 1–40 Hz, and resampled them to 100 Hz. Each channel was then z-scored within each window.

**LibriBrain.** We retained the 204 planar gradiometer channels, applied notch filters at 50 and 100 Hz, band-pass filtered the signals at 1–40 Hz, and resampled them to 100 Hz. Each channel was z-scored across each recording and again within each window.

## Submit the paper experiments

From the repository root, inspect the selected commands:

```bash
bash reproduce_paper.sh --dataset all --experiment all
```

Submit a dataset's model-comparison and scaling jobs:

```bash
PYTHON=/path/to/python bash reproduce_paper.sh --dataset pku --experiment tables --submit
PYTHON=/path/to/python bash reproduce_paper.sh --dataset pku --experiment scaling --submit
```

`--dataset` accepts `pku`, `spar`, `sem`, `libri`, or `all`.
`--experiment` accepts `tables`, `scaling`, or `all`. Without
`--submit`, the wrapper prints commands without launching jobs. The
submission scripts write run-specific configuration snapshots and submit
Slurm arrays. Logs and results are written under the corresponding project.

The model-comparison jobs include SMTNet, CNN-LSTM, DilatedConv,
EEGConformer, AWaveNet, CNN+TCN, and component ablations. Their model keys
are `brain_magic_speech_v7`, `cnn_lstm`, `dilated_conv`,
`eeg_conformer`, `awavenet`, `pnpl_cnn_tcn`,
`brain_magic_no_subject_attn`, `brain_magic_no_short_conv`, and
`brain_magic_no_feature_encoder`. LibriBrain uses the eight applicable
keys, excluding the subject-projection ablation. The model dimensions and
depths are specified in each project's `model_sweep.yaml`.

## Evaluation protocol

Signals and speech labels are segmented into 12-second windows. Training
windows use a 6-second stride; validation and test windows are
nonoverlapping. Multi-subject models pool training windows across subjects,
then select a checkpoint and a threshold for each subject from validation
Macro_Acc. Threshold candidates run from 0.01 to 0.99 in steps of 0.01.
The selected checkpoint and threshold are applied to that subject's test
set. For binary speech/silence labels,
`Macro_Acc = (speech recall + silence recall) / 2`.

The SparrKULee submitter verifies the common validation/test story pair
against the prepared recordings before submitting jobs. The shared model
settings include batch size 64, AdamW with learning rate `1e-3`,
mean-squared-error loss, and up to 100 epochs. The training code retains
the five checkpoints with the lowest global validation loss for
subject-specific checkpoint selection.

## Training-data scaling

Scaling uses 5%, 10%, 20%, 50%, 80%, and 100% of each subject's training
recording duration. Each subset is a chronological prefix in trial order;
a prefix may end inside a trial. Window segmentation is applied after the
prefix is selected. The validation and test sets remain fixed across
proportions. Each scaling project provides
`scaling/aggregate_results.py` to summarize completed runs.

## Sources

- [PKU-EEG](https://openneuro.org/datasets/ds008834/versions/1.0.0)
- [SparrKULee](https://doi.org/10.3390/data9080094)
- [SMN4Lang](https://doi.org/10.1038/s41597-022-01708-5)
- [LibriBrain](https://arxiv.org/abs/2506.02098)
- [MEBM-Speech architecture](https://arxiv.org/abs/2603.02255)
- [CNN+TCN implementation](https://github.com/OpenTSLab/MEG-to-Speech-Detection-for-the-LibriBrain-Competition-NeurIPS-2025)
