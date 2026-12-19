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
| Trained final model (ONNX) | GitHub release [`via-video-quality-v2`](https://github.com/83759/via-video-quality/releases/tag/via-video-quality-v2) |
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
8. [Optional: mise shortcuts](#optional-mise-shortcuts)
9. [Tests](#tests)

## Run the trained model on a video

This needs no GPU, no PyTorch and no dataset access.

1. Download the trained model (about 88 MB) into `models/via-video-quality-v2/`:

   ```sh
   scripts/download_models.sh
   ```

   This uses the [GitHub CLI](https://cli.github.com) (run `gh auth login`
   first). Without it, download the five `.onnx` files and `settings.json` from
   the [release page](https://github.com/83759/via-video-quality/releases/tag/via-video-quality-v2)
   into `models/via-video-quality-v2/`.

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
chosen by cross-validation) and the t0 probabilities. It runs the same ONNX models as
the phone app. Use `--models DIR` for another model folder or `--max-frames 0`
to process all frames (default 120). Run `python src/predict_video.py --help`
for all options.

## The final model

The Task-Decoupled DINOv2-TCN (report, Section II-B and Fig. 1) gives each task
its own branch:

![Task-Decoupled DINOv2-TCN architecture](report/figures/architecture.png)

*(a) Three TCNs read frozen DINOv2 features of the centre crop; a second DINOv2,
partly fine-tuned on the whole frame, predicts ROI absence. (b) Dilated temporal
convolutions: each layer looks twice as far as the previous one.*

- **Quality TCN**: a temporal convolutional network over frozen DINOv2 ViT-S/14
  features of the centre crop of every frame. Gives blur, reflections, blood
  and occlusion.
- **ROI branch**: a DINOv2 ViT-S/14 with its last 4 blocks fine-tuned on the
  whole, letterboxed frame. Gives "cervix absent" for each frame.
- **t0 TCN** and **presence TCN**: two temporal networks over the same frozen
  features. Give the t0 frame and whether t0 is visible.

| Part | Code |
| --- | --- |
| Training and candidate settings | `src/experiments/dinov2_final/experiment.py`, `training.py`, `settings.py` |
| Decision thresholds (median over the CV folds) and test scoring | `report/scripts/compare_models.py` |
| Losses and the t0 shift augmentation | `src/experiments/dinov2_final/loss.py`, `augmentation.py` |
| Test-set evaluation of a trained run | `src/experiments/dinov2_final/evaluate.py` |
| Cross-validation of its candidate settings | `src/experiments/dinov2_final/cv.py` |
| Frozen DINOv2 encoder and TCN | `src/methods/dinov2_tcn/`, `src/methods/video_tcn/` |
| ROI branch | `src/methods/dinov2_roi/` |
| Presence TCN and the combined pipeline | `src/methods/dinov2_final/`, `src/methods/per_label/` |
| Export to ONNX for the app and `predict_video.py` | `webapp/export_models.py` |

The released model uses the settings and decision thresholds chosen by
cross-validation, and is the one evaluated once on the test set in the report.
`scripts/download_models.sh --run` also downloads its PyTorch checkpoints into
`results/`.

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
```

From the repository root, run `python src/main.py --help` to list experiments
and options. To check your dataset setup without training, run
`python src/main.py --experiment dummy --config config.json`.
Each run writes its outputs to `results/experiments/<name>/<timestamp>/`.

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

`S` is `fold1` to `fold5`, or `holdout`: the validation split the shipped
model is trained on.

## Installation and data

**Python.** Python 3.10 or later (we used 3.10 on the cluster and 3.11
locally) with the libraries in `requirements.txt`: PyTorch 2, torchvision, timm
(DINOv2 weights), scikit-learn, NumPy, Pillow, Matplotlib and tqdm.

```sh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

This also installs ONNX and ONNX Runtime for export and inference, OpenCV
for video files and SciPy for the report. Pretrained DINOv2 and ResNet-18 weights are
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
# 1. Run all final model candidates and the four baselines on the same splits.
for split in holdout fold1 fold2 fold3 fold4 fold5; do
  python src/main.py --experiment dinov2_final_cv --config config.json --split "$split"
  python src/main.py --experiment model_comparison --config config.json --split "$split"
done

# 2. The shipped model, with the settings chosen by cross-validation; then once
#    on the test set
python src/main.py --experiment dinov2_final --config config.json
python src/main.py --experiment dinov2_final_evaluate --config config.json \
  --checkpoint results/experiments/dinov2_final/RUN/best_roi.pt --final-test
```

Then score the runs, which also fixes the final model's thresholds and applies
them to the test set, and build the report (needs `scipy` and a LaTeX
installation with `latexmk`):

```sh
# 3. Scores, CV thresholds and test results, then the report
python report/scripts/build_manifest.py results FINAL_RUN TEST_RUN report/scripts/manifest.json
cd report
python scripts/compare_models.py scripts/manifest.json data          # several minutes
python scripts/build_assets.py scripts/manifest.json data/comparison.json
latexmk -pdf main.tex
cd ..

# 4. Export the shipped model with those thresholds for the app and predict_video.py
python webapp/export_models.py --run FINAL_RUN --thresholds report/data/cv_thresholds.json
```

`build_manifest.py` picks each branch's setting by its mean over the five folds
(written to `cv_selection.json`) and lists the runs. `compare_models.py`
computes the metrics, confidence intervals and tests into
`data/comparison.json`, and `build_assets.py` writes the tables and figures.
The final model's decision thresholds are the median over the five folds of
the F1-maximizing threshold on each fold's validation videos; `compare_models.py`
applies them to the test set and writes them to `data/cv_thresholds.json`.
With mise, `mise run report-score` and `mise run report` do the scoring and
the report build (see [below](#optional-mise-shortcuts)). `FINAL_RUN` is the
`dinov2_final` run directory and `TEST_RUN` the `dinov2_final_evaluate` one.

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
(`--remote-dir`, `--log-dir`, `--python`, `--results-dir`).

## Phone app

The app in `webapp/` records 120 photos at one per second and runs the final
model in the browser, on the phone's GPU when available. Nothing is uploaded.

```sh
scripts/download_models.sh --app   # copy the released models into webapp/models/
mise run app                       # serve it locally with a temporary HTTPS address
```

Phone browsers only open the camera over HTTPS. Without mise, serve `webapp/`
with any static server (for example `python -m http.server 8000 -d webapp`) and
expose it over HTTPS, for example with
`cloudflared tunnel --url http://localhost:8000`.

To export a run you trained yourself, run step 4 of
[Reproducing the results](#reproducing-the-results). The export checks the ONNX
outputs against PyTorch. Without `--thresholds` it keeps the run's own
validation-tuned thresholds.

## Optional: mise shortcuts

Everything above runs with plain Python and shell scripts. If you use
[mise](https://mise.jdx.dev), `mise.toml` defines shortcuts for the common
commands and manages Python 3.12, GitHub CLI, uv, TinyTeX, miniserve and
cloudflared.

```sh
curl https://mise.run | sh     # or: brew install mise
mise trust                     # allow this repository's mise.toml
mise tasks                     # list the tasks
```

| Task | Does |
| --- | --- |
| `mise run setup` | creates or reuses `.venv` and installs `requirements.txt`. Activate it with `source .venv/bin/activate` |
| `mise run download-models [--app] [--run] [TAG]` | `scripts/download_models.sh` with the same arguments |
| `mise run app` | serves `webapp/` with a temporary public HTTPS address for the phone |
| `mise run report` | rebuilds the report's tables and figures and compiles `report/main.pdf` (seconds) |
| `mise run report-score` | rescores the runs listed in `report/scripts/manifest.json` (several minutes), then runs `report` |
| `mise run submit --experiment NAME` | submits `src/main.py` to the cluster in `.env` with `slurm/izar.sbatch` and `config.json`, then downloads the results |
| `mise run resume JOB_ID` | reconnects to a job and downloads its logs and results |
| `mise run cancel JOB_ID` | cancels a job |

The report tasks run the scripts with uv in a throwaway Python 3.12
environment, so they need no virtual environment. For GPU jobs, use
`scripts/submit.sh` with `slurm/izar.sbatch` as shown above. Personal tasks, such as an
Izar version of `submit` with your own `.env.izar`, can go in `mise.local.toml`,
which Git ignores.

## Tests

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```

The tests use small synthetic datasets and download no weights.
