// Load the exported dinov2_tcn_roi models and run them on recorded photos.
//
// Preprocessing follows the Python pipeline (see preprocess.js): the frame
// encoder sees a centre square resized to 224 pixels, and the ROI model sees the
// whole frame letterboxed into 224 x 224 with black bars. Both models normalize
// the 0-255 RGB values themselves.

import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";

import { croppedPixels, letterboxedPixels } from "./preprocess.js";

const MODEL_DIR = "models/";
const MODEL_NAMES = ["encoder", "roi", "temporal"];
const MAX_THREADS = 4;
const DOWNLOAD_ATTEMPTS = 3;
const RETRY_DELAY_MS = 2000;

export async function loadModels(onProgress) {
  const settings = await (await fetchOk(`${MODEL_DIR}settings.json`, { cache: "no-cache" })).json();
  if (!settings.version || !settings.model_bytes) {
    throw new Error("models/settings.json is out of date; rerun webapp/export_models.py");
  }
  ort.env.wasm.numThreads = self.crossOriginIsolated
    ? Math.min(MAX_THREADS, navigator.hardwareConcurrency || 1)
    : 1;

  const files = await downloadModels(settings, onProgress);
  let backend = await chooseBackend();
  let sessions;
  try {
    sessions = await createSessions(files, backend);
  } catch (error) {
    if (backend === "wasm") {
      throw error;
    }
    console.warn("WebGPU failed, falling back to the CPU", error);
    backend = "wasm";
    sessions = await createSessions(files, backend);
  }
  return { settings, sessions, backend };
}

export async function analysePhotos(models, photos, onProgress) {
  const { settings, sessions } = models;
  const size = settings.image_size;
  const featureSize = settings.feature_size;
  const features = new Float32Array(photos.length * featureSize);
  const roiScores = new Float32Array(photos.length);

  for (let index = 0; index < photos.length; index++) {
    const image = await decode(photos[index]);
    const cropped = imageTensor(croppedPixels(image, size), size);
    const letterboxed = imageTensor(letterboxedPixels(image, size), size);

    const encoded = await sessions.encoder.run({ images: cropped });
    features.set(encoded.features.data, index * featureSize);
    const roi = await sessions.roi.run({ images: letterboxed });
    roiScores[index] = roi.roi_scores.data[0];
    onProgress(index + 1, photos.length);
  }

  const temporal = await sessions.temporal.run({
    features: new ort.Tensor("float32", features, [1, photos.length, featureSize]),
  });
  return predictions(settings, temporal.label_scores.data, temporal.t0_scores.data, roiScores);
}

// The temporal model predicts every label; its ROI column is replaced by the
// dedicated ROI model, each with its own validation-tuned threshold.
function predictions(settings, labelScores, t0Scores, roiScores) {
  const names = settings.target_names;
  const roiIndex = names.indexOf("roi");
  const frames = roiScores.length;
  const thresholds = settings.thresholds.slice();
  thresholds[roiIndex] = settings.roi_threshold;
  const scores = [];
  const flags = [];

  for (let frame = 0; frame < frames; frame++) {
    const row = Array.from(labelScores.slice(frame * names.length, (frame + 1) * names.length));
    row[roiIndex] = roiScores[frame];
    scores.push(row);
    flags.push(row.map((score, label) => score >= thresholds[label]));
  }

  const t0Index = t0Scores.indexOf(Math.max(...t0Scores));
  return {
    targetNames: names,
    scores,
    flags,
    t0Scores: Array.from(t0Scores),
    t0Frame: t0Index + 1,
  };
}

async function decode(photo) {
  const bitmap = await createImageBitmap(new Blob([photo], { type: "image/jpeg" }));
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const context = canvas.getContext("2d");
  context.drawImage(bitmap, 0, 0);
  bitmap.close();
  return context.getImageData(0, 0, canvas.width, canvas.height);
}

function imageTensor(values, size) {
  return new ort.Tensor("float32", values, [1, 3, size, size]);
}

async function chooseBackend() {
  const requested = new URLSearchParams(location.search).get("backend");
  if (requested === "wasm") {
    return "wasm";
  }
  const adapter = navigator.gpu ? await navigator.gpu.requestAdapter().catch(() => null) : null;
  return adapter ? "webgpu" : "wasm";
}

async function createSessions(files, backend) {
  const sessions = {};
  for (const name of MODEL_NAMES) {
    // The temporal model is tiny; the CPU avoids GPU transfer overhead.
    const provider = name === "temporal" ? "wasm" : backend;
    sessions[name] = await ort.InferenceSession.create(files[name], {
      executionProviders: [provider],
      graphOptimizationLevel: "all",
    });
  }
  return sessions;
}

// Download the models one at a time, retrying network failures. The service
// worker caches each finished file, so a later attempt skips it. Progress is
// the fraction of all model bytes downloaded so far.
async function downloadModels(settings, onProgress) {
  const sizes = settings.model_bytes;
  const total = MODEL_NAMES.reduce((sum, name) => sum + sizes[name], 0);
  let finished = 0;
  const files = {};
  for (const name of MODEL_NAMES) {
    const file = `${name}.onnx`;
    for (let attempt = 1; !files[name]; attempt++) {
      try {
        files[name] = await download(`${MODEL_DIR}${file}?v=${settings.version}`, (loaded) => {
          onProgress((finished + loaded) / total);
        });
      } catch (error) {
        if (attempt === DOWNLOAD_ATTEMPTS) {
          throw new Error(`Could not download ${file} (${error.message}). Check the connection to the server.`);
        }
        await new Promise((resolve) => setTimeout(resolve, RETRY_DELAY_MS));
      }
    }
    finished += sizes[name];
  }
  return files;
}

async function download(url, onProgress) {
  const response = await fetchOk(url);
  const chunks = [];
  let loaded = 0;
  const reader = response.body.getReader();
  for (let read = await reader.read(); !read.done; read = await reader.read()) {
    chunks.push(read.value);
    loaded += read.value.length;
    onProgress(loaded);
  }

  // Copy in memory: a Blob this large can be stored on disk, and reading it
  // back fails on some Android phones.
  const body = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    body.set(chunk, offset);
    offset += chunk.length;
  }
  return body;
}

async function fetchOk(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    throw new Error(`Could not load ${url} (${response.status})`);
  }
  return response;
}
