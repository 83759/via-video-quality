# Repository structure

Follow `.agents/skills/clean-code/SKILL.md` when editing code. Keep changes small
and preserve the separation between architectures, experiments, and evaluation.

## Where code belongs

| Location | Responsibility |
| --- | --- |
| `src/methods/` | Reusable architectures and their train/predict interfaces. No runnable experiments, dataset splitting, hyperparameter searches, or reporting. |
| `src/methods/<name>/model.py` | Neural network layers and forward pass. Algorithmic methods may implement their algorithm directly in `method.py`. |
| `src/methods/<name>/method.py` | Wrap the architecture with preprocessing, prediction, and training/checkpoint support as needed. |
| `src/methods/base.py` | Common prediction contract. Scores and binary labels follow the method's declared `target_names`. |
| `src/methods/torch_method.py` | Shared PyTorch training, prediction, and checkpoint mechanics. Experiments supply the optimizer, loss, and training settings. |
| `src/experiments/` | Runnable experiments and playgrounds. Choose architectures, hyperparameters, validation splits, augmentation, searches, and analysis here. Saliency maps and checkpoint evaluation also belong here. |
| `src/experiments/common.py` | Optional helpers for experiments, including validation splitting and saving run settings and case assignments. |
| `src/testing/` | Common evaluation of a supplied method's predictions: metrics, prediction exports, and plots. No training or parameter/threshold tuning. |
| `src/data.py` | Annotation loading, label definitions, and the shared train/test split. |
| `src/configuration.py` | Load dataset paths from `config.json`. Model and experiment parameters belong in Python code. |
| `src/main.py` | Thin CLI dispatcher. Register runnable experiments in `EXPERIMENTS`; keep their implementation in `src/experiments/`. |
| `scripts/`, `slurm/`, `mise.toml` | Cluster submission, monitoring, downloads, and resource requests. |
| `tests/` | Automated checks of method behavior, splits, training, and evaluation. |
| `results/experiments/<name>/<timestamp>/` | Generated checkpoints, settings, split assignments, histories, and evaluation outputs. |

Methods must not import experiments or testing. Experiments connect methods,
data, and testing. Keep reusable method mechanics separate from experiment
choices; do not add a new configuration framework for routine parameters.

## Data and evaluation

- `CervixQualityDataset.train` contains 85% of videos and `.test` contains 15%.
  The deterministic selection balances labels at frame and video levels. All
  frames from a video stay in one partition, and all methods share the test set.
- Experiments choose validation splits within `dataset.train`. Keep videos
  together to avoid leakage. The current CNN recipe uses a seeded 80/20 video
  shuffle, which does not perform the test split's label balancing.
- Fit models and choose settings using training and validation data. Use
  `testing.evaluate` for validation and `testing.test(method, dataset, ...)` for
  final evaluation on `dataset.test`. Do not use test results for grid search or
  threshold selection.
- Each runnable experiment owns its architecture choice and parameter values;
  experiments must not import other runnable experiments to reuse their settings
  or training procedure. Shared procedures belong in neutral helper modules.
- The baseline and branched CNN experiments supply their own settings to
  `src/experiments/cnn_training.py`. It restores the best validation checkpoint
  and chooses per-label thresholds maximizing validation F1 before calling the
  common test pipeline. Thresholds are saved in the checkpoint and recorded in
  `thresholds.json`; labels missing either validation class retain their initial
  threshold. Release persistent training and
  validation workers before starting test workers.
- Save settings and video assignments with each run. `settings.json` is a run
  record, not an input configuration. New output files belong under `results/`;
  `src/experiments/cnn/versions/` contains historical results.
- Always create experiment directories through `create_run_dir`. Under Slurm it
  registers each run in `results/jobs/<job-id>.json` as soon as the directory
  exists, so failed jobs can still yield partial results. The manifest contains
  `job_id` and `run_dirs`, with paths relative to the remote `results/` directory.
  One job can register multiple experiment runs.
- Submission and resume download that manifest as `results/<job-id>/job.json`
  and its complete run directories as
  `results/<job-id>/experiments/<name>/<timestamp>/`, alongside the job logs.
  `--results-dir` changes the local parent directory. Files stay inside their run
  directories; do not copy plots or checkpoints into the repository root.
  Jobs without a manifest download logs only and report the missing mapping.

## Adding and running an experiment

Add a reusable method under `src/methods/<name>/`, then an experiment module with
`run(dataset_config)` under `src/experiments/`. Register its name in
`src/main.py`. Reuse the shared test pipeline instead of implementing metrics in
each experiment.

Run commands from the repository root. Do not assume `mise` is installed; use
Python and the submission script directly:

```bash
python src/main.py --experiment branched_cnn --config config.json
./scripts/submit.sh src/main.py --batch slurm/jed.sbatch --env .env \
  --config config.json -- --experiment branched_cnn
./scripts/submit.sh --resume JOB_ID
./scripts/submit.sh --cancel JOB_ID --env .env.izar
PYTHONPATH=src python -m unittest discover -s tests -v
```

If `mise` is available, `mise submit --experiment branched_cnn` and
`mise resume JOB_ID` are optional shortcuts. `mise cancel JOB_ID --env .env.izar`
cancels a job on the cluster selected by the env file. Cancellation uses remote
`scancel`; use resume afterward to download partial results. The submission script forwards
arguments after `--` to Python. Slurm resource options belong in the batch files
under `slurm/`.

The two batch files are `slurm/jed.sbatch` for CPU jobs and `slurm/izar.sbatch`
for GPU jobs.

Set `REMOTE_DIR` and `REMOTE_LOG_DIR` in `.env` for the target machine. The
defaults are `via-video-quality` under the remote home and `logs` under that
working directory. `--remote-dir` and `--log-dir` override these settings for
both submission and resume. To resume an older job, use its original working
and log directories.
