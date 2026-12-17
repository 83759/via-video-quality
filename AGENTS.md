# Repository structure

Follow `.agents/skills/clean-code/SKILL.md` when editing code. Keep changes small
and preserve the separation between architectures, experiments, and evaluation.

## Where code belongs

| Location | Responsibility |
| --- | --- |
| `src/methods/` | Reusable architectures and their train/predict interfaces. No runnable experiments, dataset splitting, hyperparameter searches, or reporting. |
| `src/methods/<name>/model.py` | Neural network layers and forward pass. Algorithmic methods may implement their algorithm directly in `method.py`. |
| `src/methods/<name>/method.py` | Wrap the architecture with preprocessing, prediction, and training/checkpoint support as needed. |
| `src/methods/base.py` | Common tensor predictions and identified dataset predictions, plus the method-pipeline contract. |
| `src/methods/frame_pipeline.py` | Frame preprocessing, data loading, and dataset inference for image methods. |
| `src/methods/video_tcn/pipeline.py` | Complete-video adaptation, frozen feature extraction/caching, batching, and dataset inference. |
| `src/methods/torch_method.py` | Shared PyTorch training, prediction, and checkpoint mechanics. Experiments supply the optimizer, loss, and training settings. |
| `src/experiments/<name>/experiment.py` | Runnable experiment and its parameter choices. Keep related evaluation, explanation, and loss choices in this subfolder. Configure method-pipeline options here. |
| `src/experiments/` | Shared experiment helpers and experiment subfolders. No runnable experiments directly in this directory. |
| `src/experiments/common.py` | Optional helpers for experiments, including validation splitting and saving run settings and case assignments. |
| `src/testing/` | One evaluator for standardized predictions: ground-truth alignment, metrics, exports, and plots. No model-input adaptation, data loading, or inference loops. |
| `src/data.py` | Canonical frame and video annotations, t0 labels, and shared train/test assignments. |
| `src/methods/video_tcn/data.py` | Adapt canonical video records to cached feature tensors and padded batches. No annotation loading or split selection. |
| `src/configuration.py` | Load dataset paths from `config.json`. Model and experiment parameters belong in Python code. |
| `src/predict_video.py` | Standalone script running a downloaded model release (`models/<tag>/`, from `scripts/download_models.sh`) on one video, frame folder, or ZIP with ONNX Runtime, reproducing the app's predictions. No training or evaluation. |
| `src/main.py` | Thin CLI dispatcher. Register runnable experiments in `EXPERIMENTS`; keep their implementation in `src/experiments/`. |
| `webapp/` | Phone web app that records 120 photos at 1 fps and runs an exported `dinov2_final` run on the device, taking each output from the final model's fixed sources (`FINAL_LABEL_SOURCES` in `src/experiments/dinov2_final/experiment.py`). `export_models.py` writes the ONNX models to `webapp/models/` and checks them against PyTorch; `scripts/download_models.sh --app` copies a release there. No training or evaluation. |
| `scripts/`, `slurm/`, `mise.toml` | Cluster submission, monitoring, downloads, and resource requests. |
| `tests/` | Automated checks of method behavior, splits, training, and evaluation. |
| `results/experiments/<name>/<timestamp>/` | Generated checkpoints, settings, split assignments, histories, and evaluation outputs. |
| `models/<tag>/` | Model releases downloaded by `scripts/download_models.sh` (not committed). Not for experiment outputs. |

Methods must not import experiments or testing. Experiments connect methods,
data, and testing. Keep reusable method mechanics separate from experiment
choices; do not add a new configuration framework for routine parameters.

Keep one source of dataset records in `data.py`. Methods may provide transforms,
feature views, and batch collation for those records. They must reuse the shared
partition assignments rather than rereading annotations or creating a second
dataset definition. Frame access remains available through `dataset[index]`;
`dataset.videos`, `train_videos`, and `test_videos` expose the video records.
Exam-level annotations are optional for frame-only experiments; experiments
that train on t0 must require them explicitly.

Every method pipeline implements `predict(dataset) -> DatasetPredictions`.
This result identifies every frame by `(case_id, frame_index)`, declares the
predicted labels in `target_names`, and contains score and binary-decision arrays
in that order. Optional `t0` locations map case IDs to predicted frame numbers;
`t0_scores` aligns with the same frame identifiers. Never return ground truth
from the prediction pipeline.

Testing calls the pipeline once with the canonical test partition. The pipeline
owns all preprocessing, feature extraction, sequence grouping, padding, and
batching. Testing joins predictions to annotations by identifier and rejects
missing, duplicate, or out-of-partition results. Keep batch sizes, worker counts,
and cache settings on the method pipeline, not on `testing.test`.

## Data and evaluation

- `CervixQualityDataset.train` contains 85% of videos and `.test` contains 15%.
  The deterministic selection balances labels at frame and video levels. All
  frames from a video stay in one partition, and all methods share the test set.
- Experiments choose validation splits within `dataset.train`. Keep videos
  together to avoid leakage. The current CNN recipe uses a seeded 80/20 video
  shuffle, which does not perform the test split's label balancing.
- Fit models and choose settings using training and validation data. Use
  `testing.evaluate` for validation and `testing.test(pipeline, dataset, ...)` for
  final evaluation on `dataset.test`. Do not use test results for grid search or
  threshold selection.
- Training, tuning, and saliency default to development/fitted validation
  diagnostics under `validation/`. Only an explicit `--final-test` may invoke
  held-out evaluation, under `test/`. Record the choice in settings. Standalone
  checkpoint and Laplacian test commands also require this flag; dummy smoke
  checks use development cases without requiring it. Frozen feature extraction
  must not read test images before final evaluation is explicitly requested.
- Each runnable experiment owns its architecture choice and parameter values;
  experiments must not import other runnable experiments to reuse their settings
  or training procedure. Shared procedures belong in neutral helper modules.
- `video_tcn` uses a frozen ImageNet ResNet-18 encoder and a temporal CNN over
  each complete video. Frame quality uses weighted BCE and visible t0 locations
  use cross-entropy over frame positions. `t0` is the moment acetic acid is
  applied; confirm the annotation export's units before interpreting that task.
  The loader assumes the exported numeric t0 values are
  matched to 1-based extracted frame numbers; blanks and `not visible` are
  excluded from event supervision and event metrics. Do not invent timestamps.
  Settings belong in `src/experiments/video_tcn/experiment.py`; cached image features live
  under `results/features/resnet18/`, keyed by encoder and source image metadata.
  Only the temporal model trains. It restores the best combined validation-loss
  checkpoint before threshold tuning and fitted validation evaluation. Final
  testing is optional and requires `--final-test`.
- `video_tcn_tune` owns its search settings in
  `src/experiments/video_tcn_tune/experiment.py`. Trials share one development
  split and fixed loss weights, stop early without validation improvement, and
  are ranked by their best combined validation loss. Only the selected checkpoint
  may reach the shared test set, and only with `--final-test`. Save per-trial
  diagnostics under `trials/`, the
  comparison in `trials.csv`, and the selected trial in `selection.json`.
  Shared video training helpers belong in `src/experiments/video_tcn/training.py`;
  do not import settings or procedures from another runnable experiment.
- `dinov2_tcn` and `dinov2_tcn_tune` follow the same validation-only policy,
  using frozen pretrained DINOv2 ViT-S/14 features and their own experiment
  settings. Extract development cases only until explicit final testing. The
  encoder is frozen, not finetuned. `dinov2_tcn_evaluate` requires `--final-test`
  and restores saved temporal architecture and thresholds without retraining.
- `dinov3_resnet` predicts blurry, reflections, blood, and occlusion with a
  temporal CNN over frozen DINOv3 ViT-S/16 features, and ROI and t0 with a
  finetuned ResNet-18 on whole, uncropped frames without temporal context.
  Each branch selects one searched setting by validation loss.
  `dinov3_resnet_evaluate --checkpoint RUN/best_temporal.pt --final-test`
  restores both branches and thresholds without retraining.
- `dinov2_tcn_roi --checkpoint DINOV2_TCN.pt` keeps a fitted `dinov2_tcn`
  frozen for every other output and trains an ROI-only DINOv2 ViT-S/14 copy
  on letterboxed whole frames with augmentation, reusing that checkpoint's
  development split. The number of trainable final blocks is chosen by ROI
  validation loss. `dinov2_tcn_roi_evaluate --checkpoint RUN/best_roi.pt
  --final-test` restores both models without retraining.
- `dinov2_best_per_label` takes each label and t0 from whichever candidate
  scores best on validation: a frozen fitted `dinov2_tcn`; a temporal CNN over
  frozen DINOv2 features of whole portrait frames, with patch tokens also
  averaged over a frozen cervix U-Net mask and a frame-wise ROI head reading
  the mask statistics; and, for ROI only, a finetuned DINOv2 that also reads
  those statistics. The last two train here, on the `dinov2_tcn` checkpoint's
  split. The U-Net weights are not in the repository; place them at
  `results/models/cervix_segmentation/resnet34_best_model.pth`.
  `dinov2_best_per_label_evaluate --checkpoint RUN/best_roi.pt --final-test`
  restores the run without retraining.
- `dinov2_final` takes blur, reflections, blood, and occlusion from a temporal
  CNN over frozen DINOv2 features (`quality_tcn`), ROI from a finetuned DINOv2
  reading the whole letterboxed frame (`roi_branch`), and t0 and whether t0 is
  visible from two t0 temporal CNNs. It does not use the cervix segmentation;
  runs fitted with it cannot be restored or exported. These fixed sources are
  `FINAL_LABEL_SOURCES`; other candidates are scored on validation only as
  diagnostics. It trains only the settings chosen by `dinov2_final_cv`
  (`CV_SELECTED`); `dinov2_final_cv` compares all the candidates.
  `dinov2_final_evaluate --checkpoint RUN/best_roi.pt --final-test` restores
  the run without retraining.
- All experiments use `src/testing/pipeline.py`. Optional event reports in
  `src/testing/events.py` export t0 scores, predictions, error metrics, and an
  error plot without running a model. `video_tcn_evaluate --checkpoint PATH` evaluates saved temporal
  weights and thresholds with the same frozen encoder and shared test split;
  this command requires `--final-test`.
- The baseline and branched CNN experiments supply their own settings to
  `src/experiments/cnn_training.py`. It restores the best validation checkpoint
  and chooses per-label thresholds maximizing validation F1 before reporting
  fitted validation diagnostics. Only `--final-test` enables the common test
  pipeline. Thresholds are saved in the checkpoint and recorded in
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

Add a reusable method under `src/methods/<name>/`, then define
`run(dataset_config)` in `src/experiments/<name>/experiment.py`. Register its name in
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
`mise resume JOB_ID` are optional shortcuts. `mise download-models` runs
`scripts/download_models.sh`; `mise report` rebuilds the report. `mise cancel JOB_ID --env .env.izar`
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
