# Phone app

A web app that runs on any recent Android phone (and iPhone) and can be added
to the home screen like a normal app. It:

1. takes one photo per second with the rear camera, 120 photos in total;
2. keeps the photos, then runs the model on the phone (nothing is uploaded);
3. shows, for every photo, whether it is blurry, has the cervix out of view
   (ROI), reflections, blood, or occlusion, whether the acetic acid
   application (t0) is in the recording, and its frame.

The model is a fitted `dinov2_final` run (`source_run` in
`webapp/models/settings.json` names it). Each output comes from the final
model's fixed source, with that source's validation-tuned threshold:

- `quality_tcn`: blurry, reflections, blood, and occlusion, from a temporal
  CNN over frozen DINOv2 ViT-S/14 class tokens of the centre square of each
  photo;
- `roi_branch`: ROI, from a finetuned DINOv2 over the whole letterboxed photo
  and the frozen cervix U-Net's mask statistics;
- `t0_loc`: the t0 frame, from a temporal CNN over the same features as
  `quality_tcn`;
- `t0_event`: whether t0 is in the recording at all.

Photos and results can be saved as a ZIP (photos plus `results.csv`) or as the
CSV alone.

## Export the models

The models are not committed. Create them from the run's checkpoints, from the
repository root. The cervix U-Net weights must be at
`results/models/cervix_segmentation/resnet34_best_model.pth`.

```bash
pip install torch torchvision timm onnx onnxruntime onnxscript segmentation-models-pytorch
python webapp/export_models.py --run results/JOB/experiments/dinov2_final/TIMESTAMP
```

This writes to `webapp/models/`: `dinov2.onnx` (44 MB, shared by every
source), `segmenter.onnx` (the U-Net, 49 MB), `cervix_features.onnx`,
`roi.onnx` (44 MB, only when ROI comes from `roi_branch`), one small temporal
model per selected source, and `settings.json`. Weights are stored as float16
to halve the download; computation stays float32. The script runs one short
video through the exported models and stops if any output differs from
PyTorch by more than 0.01 (it is about 0.003).

## Run it on a phone

The camera only works on `https://` pages or on `localhost`.

**Over USB, for testing.** Serve the folder and forward the port to the phone:

```bash
cd webapp
python3 -m http.server 8000
adb reverse tcp:8000 tcp:8000
```

Then open `http://localhost:8000` in Chrome on the phone.

**Without USB.** With [mise](https://mise.jdx.dev), `mise install` installs
`miniserve` and `cloudflared`, and `mise app` serves this folder and prints a
temporary `https://….trycloudflare.com` address to open on the phone. It needs
no Cloudflare account. Anyone with the address can load the app while the
task runs; photos never leave the phone. Stop it with Ctrl-C.

**Hosted.** Copy the `webapp/` folder, including `models/`, to any static
HTTPS host (for example GitHub Pages). Open the address in Chrome and choose
*Add to Home screen*. The models (about 140 MB) download once; after that the
app works offline.

## How it runs

- `capture.js` takes the photos. `model.js` prepares each photo like the
  Python pipeline (the centre square at 224 x 224 for DINOv2; the whole photo
  turned upright at 384 x 384 for the U-Net, and that image downsized to
  224 x 224 for DINOv2; the whole photo with black bars at 224 x 224 for
  `roi_branch`) and runs the models with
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

t0 is the most likely frame according to the selected t0 source. That model
always names a frame, because its training excluded videos without a visible
t0, so the app also shows `t0_event`'s decision on whether the application is
in the recording.
