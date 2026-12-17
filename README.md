# via-video-quality

Copy the configuration templates.

```sh
cp .env.example .env
cp config.example.json config.json
```

Set your SCITAS SSH details in `.env` and the dataset directory in
`config.json`. Both files are ignored by Git.

## Code map

The report's final model, the Task-Decoupled DINOv2-TCN, is the `dinov2_final`
experiment. Other packages are the baselines compared in the report, or earlier
explorations that are kept but not reported.

| Role | Experiment (`src/experiments/`) | Method code (`src/methods/`) |
| --- | --- | --- |
| **Final model** | `dinov2_final` (train), `dinov2_final_evaluate` (test) | `dinov2_final`, `dinov2_tcn`, `dinov2_roi`, `video_tcn`, `per_label` |
| Cross-validation of its candidate settings | `dinov2_final_cv --split S` | as above |
| Baseline: simple CNN | `cnn` | `cnn`, `frame_pipeline.py` |
| Baseline: branched CNN | `branched_cnn` | `branched_cnn`, `frame_pipeline.py` |
| Baseline: ResNet-18 + TCN | `video_tcn` | `video_tcn` |
| Baseline: DINOv2 + TCN | `dinov2_tcn` | `dinov2_tcn`, `video_tcn` |
| Baselines retrained on the CV splits | `model_comparison --split S` | as above |
| Explored, not in the report | `video_tcn_tune`, `dinov2_tcn_tune`, `dinov2_t0_tune`, `dinov2_tcn_roi`, `dinov2_best_per_label`, `dinov3_resnet`, `laplacian` | `dinov2_cervix`, `dinov3_resnet`, `laplacian` |
| Infrastructure check | `dummy` | `dummy` |

`S` is `holdout` or `fold1` to `fold5`. Shared code: `src/data.py` (dataset and
test split), `src/experiments/common.py` (validation splits and folds),
`src/testing/` (metrics), `src/methods/base.py` and `torch_method.py`.
Released weights: `scripts/download_models.sh`, then `src/predict_video.py`
runs them on one video; `webapp/` runs them on a phone. The report's tables
and figures come from `report/scripts/` (`build_manifest.py`, then
`compare_models.py`, then `build_assets.py`).

Training defaults to development mode. The existing case partitions, training,
validation-loss checkpoint selection, and validation-F1 threshold selection are
unchanged. These commands produce fitted validation diagnostics without reading
held-out test images or making test predictions:

```sh
python src/main.py --experiment cnn --config config.json
python src/main.py --experiment branched_cnn --config config.json
python src/main.py --experiment video_tcn --config config.json
python src/main.py --experiment video_tcn_tune --config config.json
python src/main.py --experiment dinov2_tcn --config config.json
python src/main.py --experiment dinov2_tcn_tune --config config.json
```

Runs retain their checkpoints, histories, thresholds, settings, and `splits.csv`.
Metrics, predictions, and plots go under `validation/`. Settings record
`final_test: false` and `validation_metrics: "development_fitted"`. Validation
examples select checkpoints, thresholds, and tuning candidates, so these metrics
are development/fitted results, not unbiased evidence of generalization or of
threshold-tuning improvements.

The third value returned by training/search `run()` is the validation result by
default, or the test result when final testing is explicitly enabled.

Only after freezing the experimental protocol, explicitly opt into final testing:

```sh
python src/main.py --experiment cnn --config config.json --final-test
python src/main.py --experiment branched_cnn --config config.json --final-test
python src/main.py --experiment video_tcn --config config.json --final-test
python src/main.py --experiment video_tcn_tune --config config.json --final-test
python src/main.py --experiment dinov2_tcn --config config.json --final-test
python src/main.py --experiment dinov2_tcn_tune --config config.json --final-test
```

The flag records `final_test: true`, retains validation diagnostics, and adds
separate `test/` predictions and metrics using the selected checkpoint and saved
thresholds. Tuning ranks candidates by validation loss and tests only its winner.
These training commands start a fresh training run; the `*_tune` experiments
rerun their searches. `--final-test` does not load an earlier run or resume
training, and training commands reject `--checkpoint`. To test a selected checkpoint
without retraining, use the standalone evaluation commands below.
Repeated final-test evaluation used to choose models or settings invalidates the
independence of the holdout; use validation during development.

Standalone checkpoint evaluation loads saved weights and thresholds without
training or threshold tuning, and also requires explicit opt-in:

```sh
python src/main.py --experiment cnn_evaluate --checkpoint PATH/best_cnn.pt --final-test
python src/main.py --experiment video_tcn_evaluate --checkpoint PATH/best_video_tcn.pt --final-test
python src/main.py --experiment dinov2_tcn_evaluate --checkpoint PATH/best_dinov2_tcn.pt --final-test
```

The DINOv2 experiments use a frozen pretrained ViT-S/14 encoder (`timm`) and
cache 384-dimensional features for development videos only. Only the TCN and
quality/event heads train; these experiments do not finetune DINOv2. They use the
same development/fitted validation policy and opt-in final testing as ResNet18.
No pretrained weights are downloaded by the synthetic test suite.

Keep `splits.csv` beside the checkpoint. `cnn_evaluate` currently supports the
standard CNN architecture. `cnn_explain --checkpoint PATH/best_cnn.pt` produces
saliency and fitted validation diagnostics by default; append `--final-test` only
when final testing is intended. The fixed Laplacian test baseline likewise requires
`--experiment laplacian --final-test`.

Run these submission commands in Bash (Git Bash on Windows). Set `dataset.root`
to a dataset path accessible on Jed. Submit development training:

```sh
./scripts/submit.sh src/main.py --batch slurm/jed.sbatch --config config.json -- --experiment cnn
```

For an explicitly requested final evaluation, forward the flag after `--`:

```sh
./scripts/submit.sh src/main.py --batch slurm/jed.sbatch --config config.json -- --experiment cnn --final-test
```

For an untrained infrastructure smoke check using development cases:

```sh
./scripts/submit.sh src/main.py --batch slurm/jed.sbatch --config config.json -- --experiment dummy
```

Dummy checks remain flag-free and write their existing output layout; they do
not predict held-out cases. They are execution checks, not clinical evidence.

For CNN training on Izar, prepare your own ignored configuration files locally:

```sh
cp .env.example .env.izar
cp config.example.json config.izar.json
```

Set `SSH_HOST=izar.hpc.epfl.ch`, your own `SSH_USER`, and your SSH port/key
settings in `.env.izar`. Set `dataset.root` in `config.izar.json` to your
authorized dataset directory on Izar, with `annotations_frames.csv` available.
A Jed scratch path is not assumed to be shared. Do not commit these files.

Use your own existing Python 3.10 virtual environment with the project
requirements installed and compatible with the module stack listed in
`slurm/izar.cnn.sbatch`. When preparing that environment on Izar, load those same
modules first. The batch loads GCC 11.3.0, CUDA-enabled OpenMPI 4.1.3,
PyTorch 2.0.1, torchvision 0.15.2, and scikit-learn 1.1.1. It derives your
environment's package directory from the supplied interpreter and prepends it
to `PYTHONPATH`, ahead of the cluster packages. No account-specific path is built
into either module-loading batch file.

Use a different remote directory for each submission so queued or concurrent
jobs cannot overwrite one another's source and configuration:

```sh
REMOTE_PYTHON=/absolute/remote/path/to/your-venv/bin/python
RUN_DIR="via-video-quality/runs/cnn-$(git rev-parse --short HEAD)-$(date -u +%Y%m%dT%H%M%SZ)-$RANDOM"
./scripts/submit.sh src/main.py --batch slurm/izar.cnn.sbatch --env .env.izar \
  --config config.izar.json --python "$REMOTE_PYTHON" \
  --remote-dir "$RUN_DIR" -- --experiment cnn
```

Replace `REMOTE_PYTHON` with your environment's absolute path on Izar; local
`$HOME` may refer to a different machine. The interpreter must also work on the
login node because submission uses it before batch module initialization.
`--python` reuses that environment and skips managed dependency installation.
The CNN batch requests one GPU, 8 CPUs, 32 GB RAM, and **2 hours**. Training
remains validation-only; do not append `--final-test` for development runs.
For a module-based infrastructure check, use `slurm/izar.modules.sbatch` and
`--experiment dummy` instead (one-hour limit, no training).

Record `RUN_DIR`, the Git revision, resolved package versions, and annotation
fingerprints with the run. Resume retrieval with the same env file and remote
directory and interpreter:

```sh
./scripts/submit.sh --resume JOB_ID --env .env.izar \
  --python "$REMOTE_PYTHON" --remote-dir "$RUN_DIR"
```

The standard CNN saves loss values in `history.json`; it does not automatically
render loss curves. Its validation predictions and metric plots are retained.
The first clinical Izar run is summarized in
[CNN run 3263288](docs/experiments/cnn-izar-3263288.md), including fitted-validation
metrics and the limitations of historical comparisons.

`t0` denotes the moment acetic acid is applied. The current loader expects an
integer extracted frame number and maps it to a sequence position; it does not
convert timestamps or zero-based positions. Confirm the export's units against
the actual annotations before temporal training. At 1 fps, matching integer
ranges alone cannot establish which convention was used. Frame-only experiments
also validate the exam CSV if it exists, although they do not train on `t0`.

The script creates the remote `.venv`, installs dependencies, and streams output.
Keep the terminal open while it runs. Each experiment registers its exact run
directory in `results/jobs/<job-id>.json` using `SLURM_JOB_ID`. One job can
register multiple runs. Submission and reconnect download only those registered
directories; timestamp ordering is never used to select a job's outputs.
The remote working directory, uploaded source, and Python environment are shared.

`slurm/jed.sbatch` requests CPU resources on Jed; `slurm/izar.sbatch` requests
one GPU on Izar. Set `REMOTE_DIR` and `REMOTE_LOG_DIR` in the selected env file,
or override them with `--remote-dir` and `--log-dir`. Defaults are
`via-video-quality` under the remote home and `logs` under that working directory.
To retrieve an older job, use its original remote directories.

Logs, the retained `job-id`, and the complete output tree are downloaded into
`results/<job-id>/`. Relative paths are preserved. For CNN training this includes:

```text
results/<job-id>/
  job-id
  <job-id>.out
  <job-id>.err
  job.json
  experiments/cnn/<timestamp>/
    settings.json
    history.json
    splits.csv
    thresholds.json
    best_cnn.pt
    validation/
      predictions.csv
      metrics_summary.csv
      roc_curves.png
      confusion_matrices.png
      metrics_bar_chart.png
```

With `--final-test`, the run also contains `test/` with the same evaluation
layout. Complete run directories are retrieved as before, including tuning
trials; no submission or download flags need to change.

Other experiments retain their own output structure inside their registered run.
Files outside registered runs are not attributed to a job or copied into the
repository root. Dataset paths in `config.json` resolve relative to that uploaded
config.

To reconnect or retry a failed download without submitting another job:

```sh
./scripts/submit.sh --resume <job-id>
```

To cancel a job, select the same cluster env file used for submission:

```sh
./scripts/submit.sh --cancel <job-id> --env .env
```

Cancellation does not download results; use resume afterward for partial
outputs. Resume monitors and retrieves a job; it does not resume model training.

Use the original `--env`, `--remote-dir`, `--log-dir`, and `--results-dir` overrides
if any. Downloads are safe to repeat; a failed SSH transfer is reported and does
not extract its partial archive over a previous download. Logs are retrieved even
if artifact retrieval fails. Jobs submitted before this mapping existed can
still have their logs retrieved; a warning explains that no experiment results
were downloaded rather than attributing files from the shared directory to a job.

If execution stops after `Uploading files...`, the script identifies the failed
source archive or individual file upload and reports its exit code before any
submission is attempted. SSH startup warnings alone do not identify the cause;
keep the upload-step diagnostic with the warning when investigating a failure.
Successful setup diagnostics are saved in `submission.log` or `resume.log`
inside the job destination. Failed connections also print their diagnostics,
including failures that return no job ID.
Shell and batch files are checked out with LF endings through `.gitattributes`,
as required by Slurm batch scripts.

Offline regression checks (no Slurm submission), from PowerShell:

```powershell
$env:PYTHONPATH = 'src'
python -m unittest discover -s tests -v
```

Run `./scripts/submit.sh --help` for options.

## Reproducing the report

All commands run from the repository root; the report's numbers come from the
saved predictions of these runs.

```sh
# Task-Decoupled DINOv2-TCN on the validation split, then once on the test set
python src/main.py --experiment dinov2_final --config config.json
python src/main.py --experiment dinov2_final_evaluate --config config.json \
  --checkpoint RUN/best_roi.pt --final-test
# Candidate settings of every branch, and the baselines, on each CV split
# (S is holdout or fold1 to fold5)
python src/main.py --experiment dinov2_final_cv --config config.json --split S
python src/main.py --experiment model_comparison --config config.json --split S
```

`report/scripts/build_manifest.py RESULTS FINAL_RUN TEST_RUN report/scripts/manifest.json`
selects each branch's setting by its mean over the folds and lists the runs;
`mise run report-score` then scores them into `report/data/comparison.json`
(`compare_models.py`, several minutes), and `mise run report` rebuilds the tables
and figures from that file (`build_assets.py`) and compiles `report/main.pdf` in
a few seconds.
`scripts/download_models.sh` downloads the released ONNX models and
`src/predict_video.py` runs them on one video.
