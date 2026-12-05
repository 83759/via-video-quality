# Phone app

A web app that runs on any recent Android phone (and iPhone) and can be added
to the home screen like a normal app. It:

1. takes one photo per second with the rear camera, 120 photos in total;
2. keeps the photos, then runs the model on the phone (nothing is uploaded);
3. shows, for every photo, whether it is blurry, has the cervix out of view
   (ROI), reflections, blood, or occlusion, and the frame where acetic acid is
   applied (t0).

The model is the `dinov2_tcn_roi` run
`results/3271655/experiments/dinov2_tcn_roi/20261130T224621964493Z`:
a frozen DINOv2 ViT-S/14 and temporal CNN for blur, reflections, blood,
occlusion, and t0, and a finetuned DINOv2 for ROI. Thresholds are the
validation-tuned ones saved in that run.

Photos and results can be saved as a ZIP (photos plus `results.csv`) or as the
CSV alone.

## Export the models

The models are not committed. Create them from the run's checkpoints, from the
repository root:

```bash
pip install torch torchvision timm onnx onnxruntime onnxscript
python webapp/export_models.py \
  --run results/3271655/experiments/dinov2_tcn_roi/20261130T224621964493Z
```

This writes `encoder.onnx` and `roi.onnx` (about 44 MB each),
`temporal.onnx`, and `settings.json` to `webapp/models/`. Weights are stored as
float16 to halve the download; computation stays float32. The script runs one
short video through the exported models and stops if any probability differs
from PyTorch by more than 0.01 (it is about 0.002).

## Run it on a phone

The camera only works on `https://` pages or on `localhost`.

**Over USB, for testing.** Serve the folder and forward the port to the phone:

```bash
cd webapp
python3 -m http.server 8000
adb reverse tcp:8000 tcp:8000
```

Then open `http://localhost:8000` in Chrome on the phone.

**Hosted.** Copy the `webapp/` folder, including `models/`, to any static
HTTPS host (for example GitHub Pages). Open the address in Chrome and choose
*Add to Home screen*. The models (about 90 MB) download once; after that the
app works offline.

## How it runs

- `capture.js` takes the photos. `model.js` prepares each photo like the
  Python pipeline (centre square for the frame encoder, whole frame with black
  bars for ROI, both 224 x 224) and runs the models with
  [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/).
- It uses the phone's GPU through WebGPU when Chrome supports it, otherwise
  the CPU with up to four threads. Add `?backend=wasm` to the address to force
  the CPU.
- `sw.js` caches the app, the models, and the runtime for offline use. It also
  adds the headers that allow multithreading, which static hosts cannot set,
  so the first visit reloads once.
- `preprocess.js` reproduces PIL's antialiased bicubic and bilinear resizing.
  The browser's own scaling changed blur decisions noticeably on large frames,
  so it is not used.

t0 is the most likely frame according to the model. The model always names a
frame, even when the acid application is not in the recording, because
training excluded videos without a visible t0.
