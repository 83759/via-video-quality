# Task-Decoupled DINOv2-TCN: Frame Quality and Acetic-Acid Timing in Smartphone VIA Videos

CS-433 Machine Learning (EPFL, Fall 2026), ML4Science project hosted by EPFL LTS5,
supervised by Camille Cathala.
Houssameddine Abous, Amir Bouchaoui, Habib Aissa.

Smartphone videos of visual inspection with acetic acid (VIA) support remote
cervical cancer screening, but many frames are unusable. For every frame of a
120-frame video, our model predicts five defects (blur, cervix absent,
reflections, blood, occlusion). For every video, it predicts whether the moment
acetic acid is applied (t0) is visible, and at which frame.

| What | Where |
| --- | --- |
| Report (4 pages + appendix) | [`report/main.pdf`](report/main.pdf) |
| Pitch slides (3rd place in the course pitch) | [`slides/pitch.pdf`](slides/pitch.pdf) |
| Final model code | [`src/experiments/dinov2_final/`](src/experiments/dinov2_final/) |
| Trained final model (ONNX) | GitHub release [`via-video-quality-v1`](https://github.com/83759/via-video-quality/releases/tag/via-video-quality-v1) |
| Run the trained model on a video | [`src/predict_video.py`](src/predict_video.py), see [below](#run-the-trained-model-on-a-video) |
| Phone app | [`webapp/`](webapp/) |

## Contents

1. [Run the trained model on a video](#run-the-trained-model-on-a-video)
2. [The final model](#the-final-model)
3. [Repository structure](#repository-structure)
4. [Installation and data](#installation-and-data)
5. [Reproducing the results](#reproducing-the-results)
6. [Running on the SCITAS clusters](#running-on-the-scitas-clusters)
7. [Phone app](#phone-app)
8. [Tests](#tests)

## Run the trained model on a video

This needs no GPU, no PyTorch and no dataset access.

1. Download the trained model (about 88 MB) into `models/via-video-quality-v1/`:

   ```sh
   scripts/download_models.sh
   ```

   This uses the [GitHub CLI](https://cli.github.com) (run `gh auth login`
   first). Without it, download the five `.onnx` files and `settings.json` from
   the [release page](https://github.com/83759/via-video-quality/releases/tag/via-video-quality-v1)
   into `models/via-video-quality-v1/`.

2. Install the four packages the script needs:

   ```sh
   pip install onnxruntime numpy Pillow opencv-python-headless
   ```

3. Run it on a video file (sampled at one frame per second), a folder of frames,
   or a ZIP of frames (for example a dataset case or a ZIP saved by the app):

   ```sh
   python src/predict_video.py exam.mp4 --output predictions.csv
   python src/predict_video.py /path/to/dataset/case_002 --output predictions.csv
   ```

It prints the predicted t0 and the frames flagged for each defect. `--output`
writes one row per frame with each label's score and 0/1 decision (thresholds
chosen on validation) and the t0 probabilities. It runs the same ONNX models as
the phone app and gives the same predictions. Options: `--models DIR` for
another model folder, `--max-frames N` (default 120; 0 for all frames).

## The final model

The Task-Decoupled DINOv2-TCN (report, Section II-B and Fig. 1) gives each task
its own branch:

- **Quality TCN**: a temporal convolutional network over frozen DINOv2 ViT-S/14
  features of the centre crop of every frame. Gives blur, reflections, blood
  and occlusion.
- **ROI branch**: a DINOv2 ViT-S/14 with its last 4 blocks fine-tuned on the
  whole, letterboxed frame. Gives "cervix absent" for each frame.
- **t0 TCN** and **presence TCN**: two temporal networks over the same frozen
  features. Give the t0 frame and whether t0 is visible.

| Part | Code |
| --- | --- |
| Training, candidate settings, threshold selection | `src/experiments/dinov2_final/experiment.py` |
| Losses and the t0 shift augmentation | `src/experiments/dinov2_final/loss.py`, `augmentation.py` |
| Test-set evaluation of a trained run | `src/experiments/dinov2_final/evaluate.py` |
| Cross-validation of its candidate settings | `src/experiments/dinov2_final/cv.py` |
| Frozen DINOv2 encoder and TCN | `src/methods/dinov2_tcn/`, `src/methods/video_tcn/` |
| ROI branch | `src/methods/dinov2_roi/` |
| Presence TCN and the combined pipeline | `src/methods/dinov2_final/`, `src/methods/per_label/` |
| Export to ONNX for the app and `predict_video.py` | `webapp/export_models.py` |

The released model is the one evaluated on the test set in the report.
`scripts/download_models.sh --run` also downloads its PyTorch checkpoints and
split into `results/`.

## Repository structure

```text
src/
  main.py                  entry point: python src/main.py --experiment NAME
  data.py                  dataset, labels, t0 annotations and the fixed 85/15 test split
  configuration.py         reads the dataset path from config.json
  predict_video.py         runs the released ONNX model on one video (no training)
  methods/                 reusable models: architecture, preprocessing, training, prediction
  experiments/             one folder per runnable experiment, with its settings
    common.py              validation split, cross-validation folds, run folders
    dinov2_final/          the final model (see above)
    model_comparison/      the baselines retrained on the cross-validation folds
    cnn/, branched_cnn/,   the baselines of the report
    video_tcn/, dinov2_tcn/
    ...                    explorations not in the report (table below)
  testing/                 metrics, plots and prediction exports shared by all experiments
report/
  main.tex, sections/      the report (LaTeX)
  scripts/                 scores the runs and builds the report's tables and figures
slides/pitch.pdf           pitch slides
webapp/                    phone app running the exported model in the browser
scripts/                   cluster submission (submit.sh) and model download
slurm/                     batch files for the Jed (CPU) and Izar (GPU) clusters
tests/                     unit tests on synthetic data
docs/experiments/          notes on an early CNN run
```

Every experiment in `src/experiments/<name>/` runs with
`python src/main.py --experiment <name> --config config.json` and writes its
settings, split, checkpoints, thresholds and predictions to
`results/experiments/<name>/<timestamp>/`.

| Role in the report | Experiment (`src/experiments/`) | Model code (`src/methods/`) |
| --- | --- | --- |
| **Final model** | `dinov2_final` (train), `dinov2_final_evaluate` (test) | `dinov2_final`, `dinov2_tcn`, `dinov2_roi`, `video_tcn`, `per_label` |
| Cross-validation of its settings | `dinov2_final_cv --split S` | as above |
| Baseline 1: simple CNN | `cnn` | `cnn`, `frame_pipeline.py` |
| Baseline 2: branched CNN | `branched_cnn` | `branched_cnn`, `frame_pipeline.py` |
| Baseline 3: ResNet-18 + TCN | `video_tcn` | `video_tcn` |
| Baseline 4: DINOv2 + TCN | `dinov2_tcn` | `dinov2_tcn`, `video_tcn` |
| Baselines on the cross-validation folds | `model_comparison --split S` | as above |
| Explored, not in the report | `video_tcn_tune`, `dinov2_tcn_tune`, `dinov2_t0_tune`, `dinov2_tcn_roi`, `dinov2_best_per_label`, `dinov3_resnet`, `laplacian` | `dinov2_cervix`, `dinov3_resnet`, `laplacian` |
| Infrastructure check | `dummy` | `dummy` |

`S` is `holdout` (the validation split) or `fold1` to `fold5`.

## Installation and data

**Python.** Python 3.10 or later (we used 3.10 on the cluster and 3.11
locally) with the libraries in `requirements.txt`: PyTorch 2, torchvision, timm
(DINOv2 weights), scikit-learn, NumPy, Pillow, Matplotlib and tqdm.

```sh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Exporting the app models also needs `onnx` and `onnxruntime`, and the report
scripts also need `scipy`. Pretrained DINOv2 and ResNet-18 weights are
downloaded automatically by timm and torchvision on first use.

**Data.** The clinical videos are not public; access is managed by the hosting
lab (EPFL LTS5). The code expects this layout:

```text
DATASET_ROOT/
  annotations_frames.csv   one row per frame: case, frame and the five labels
  annotations_exams.csv    one row per video: case and t0 frame (or "not visible")
  case_001/frame_001.jpg ... frame_120.jpg
  ...
```

Copy the template and set `dataset.root`:

```sh
cp config.example.json config.json
```

**Data preparation and splits** happen in the code; there is nothing to run
beforehand. `src/data.py` reads the annotations and fixes the 45 test videos
(15%) with a deterministic search that matches label frequencies; all frames of
a video stay in one split. `src/experiments/common.py` makes the validation
split (seed 42) and the five cross-validation folds of the 255 development
videos. Frozen DINOv2 and ResNet-18 features are computed once and cached under
`results/features/`. Training never reads the test videos: only commands with
`--final-test` do.

## Reproducing the results

The report's numbers come from these runs, each under one hour on one V100 GPU:

```sh
# Final model on the validation split, then once on the test set
python src/main.py --experiment dinov2_final --config config.json
python src/main.py --experiment dinov2_final_evaluate --config config.json \
  --checkpoint results/experiments/dinov2_final/RUN/best_roi.pt --final-test

# Cross-validation: every candidate setting of the final model, and the four
# baselines, on each split (S = holdout, fold1, ..., fold5)
python src/main.py --experiment dinov2_final_cv --config config.json --split S
python src/main.py --experiment model_comparison --config config.json --split S
```

Then build the report from the saved predictions:

```sh
python report/scripts/build_manifest.py results FINAL_RUN TEST_RUN report/scripts/manifest.json
mise run report-score   # scores every run (bootstrap, several minutes)
mise run report         # rebuilds tables and figures, compiles report/main.pdf
```

`build_manifest.py` picks each branch's setting by its mean over the five folds
(written to `cv_selection.json`) and lists the runs. `compare_models.py`
computes the metrics, confidence intervals and tests, and `build_assets.py`
writes the tables and figures. Without [mise](https://mise.jdx.dev), run those
two scripts with the commands in `mise.toml`.

## Running on the SCITAS clusters

`scripts/submit.sh` uploads the code, submits a Slurm job, streams its output
and downloads the results to `results/<job-id>/`, so there is no need to log in
to the cluster. Put your SSH details in an env file and the cluster's dataset
path in a config file (both ignored by Git):

```sh
cp .env.example .env.izar             # SSH_HOST=izar.hpc.epfl.ch, SSH_USER, SSH_KEY
cp config.example.json config.izar.json
./scripts/submit.sh src/main.py --batch slurm/izar.sbatch --env .env.izar \
  --config config.izar.json -- --experiment dinov2_final
./scripts/submit.sh --resume JOB_ID --env .env.izar   # reconnect and download
./scripts/submit.sh --cancel JOB_ID --env .env.izar
```

`slurm/izar.sbatch` requests one GPU on Izar and `slurm/jed.sbatch` CPUs on
Jed. Arguments after `--` go to `src/main.py`. Each run registers itself in
`results/jobs/<job-id>.json`, so only that job's run folders are downloaded,
even after a failure. `./scripts/submit.sh --help` lists all options
(`--remote-dir`, `--log-dir`, `--python`, `--results-dir`). With mise,
`mise run submit`, `mise run resume JOB_ID` and `mise run cancel JOB_ID` are
shortcuts using `.env` and `config.json`.

## Phone app

The app in `webapp/` records 120 photos at one per second and runs the final
model in the browser, on the phone's GPU when available. Nothing is uploaded.

```sh
scripts/download_models.sh --app   # copy the released models into webapp/models/
mise run app                       # serve it locally with a temporary HTTPS address
```

To export a run you trained yourself, run
`python webapp/export_models.py --run results/experiments/dinov2_final/RUN`.
It checks the ONNX outputs against PyTorch.

## Tests

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```

The tests use small synthetic datasets and download no weights.
