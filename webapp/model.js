// Load the exported dinov2_final models and run them on recorded photos.
//
// Every photo gives two feature vectors, as in the Python pipeline (see
// preprocess.js for the resizing):
// - "dinov2": the DINOv2 class token of the centre square, 224 pixels;
// - "cervix": the photo turned upright and resized to 384 x 384, segmented by
//   the cervix U-Net and encoded by DINOv2 at 224 pixels, giving the class
//   token, the patch tokens averaged over the cervix, and mask statistics.
// When ROI comes from roi_branch, a finetuned DINOv2 also reads the whole photo
// letterboxed into 224 x 224 with those mask statistics. Temporal models then
// read each video's features, and every label is taken from the source chosen
// on validation (settings.label_sources) with that source's threshold. All
// image models normalize the 0-255 RGB values themselves.

import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";

import {
  croppedPixels,
  downsizedPixels,
  letterboxedPixels,
  planarPixels,
  portraitImage,
} from "./preprocess.js";

const MODEL_DIR = "models/";
// Small models run on the CPU, which avoids GPU transfer overhead.
const IMAGE_MODELS = new Set(["dinov2", "segmenter", "roi"]);
const ROI_SOURCE = "roi_branch";
const MAX_THREADS = 4;
const DOWNLOAD_ATTEMPTS = 3;
const RETRY_DELAY_MS = 2000;

export async function loadModels(onProgress) {
  const settings = await (await fetchOk(`${MODEL_DIR}settings.json`, { cache: "no-cache" })).json();
  if (!settings.version || !settings.label_sources) {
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
  const dinov2Size = settings.feature_size;
  const cervixSize = 2 * dinov2Size + settings.statistics_size;
  const dinov2 = new Float32Array(photos.length * dinov2Size);
  const cervix = new Float32Array(photos.length * cervixSize);
  const roiScores = sessions.roi ? new Float32Array(photos.length) : null;

  for (let index = 0; index < photos.length; index++) {
    const image = await decode(photos[index]);
    const portrait = portraitImage(image, settings.segmentation_size);

    // The centre square and the downsized portrait share one DINOv2 run.
    const squares = new Float32Array(2 * 3 * size * size);
    squares.set(croppedPixels(image, size));
    squares.set(downsizedPixels(portrait, size), 3 * size * size);
    const { tokens } = await sessions.dinov2.run({ images: imageTensor(squares, 2, size) });
    const tokenCount = tokens.dims[1];
    dinov2.set(tokens.data.subarray(0, dinov2Size), index * dinov2Size);

    const { probability } = await sessions.segmenter.run({
      images: imageTensor(planarPixels(portrait), 1, settings.segmentation_size),
    });
    const portraitTokens = new ort.Tensor(
      "float32",
      tokens.data.slice(tokenCount * dinov2Size),
      [1, tokenCount, dinov2Size],
    );
    const { features } = await sessions.cervix_features.run({
      tokens: portraitTokens,
      probability,
    });
    cervix.set(features.data, index * cervixSize);

    if (roiScores) {
      const statistics = features.data.slice(settings.statistics_start);
      const roi = await sessions.roi.run({
        images: imageTensor(letterboxedPixels(image, size), 1, size),
        extra: new ort.Tensor("float32", statistics, [1, statistics.length]),
      });
      roiScores[index] = roi.roi_scores.data[0];
    }
    onProgress(index + 1, photos.length);
  }

  const inputs = {
    dinov2: new ort.Tensor("float32", dinov2, [1, photos.length, dinov2Size]),
    cervix: new ort.Tensor("float32", cervix, [1, photos.length, cervixSize]),
  };
  const outputs = {};
  for (const [name, source] of Object.entries(settings.sources)) {
    if (name !== ROI_SOURCE) {
      outputs[name] = await sessions[name].run({ features: inputs[source.features] });
    }
  }
  return predictions(settings, outputs, roiScores, photos.length);
}

// Each label from its selected source and that source's threshold; t0 from
// the selected t0 source, and whether t0 is in the recording from t0_event.
function predictions(settings, outputs, roiScores, frames) {
  const names = settings.target_names;
  const scores = [];
  const flags = [];
  for (let frame = 0; frame < frames; frame++) {
    const row = names.map((label) => sourceScore(settings, outputs, roiScores, label, frame));
    scores.push(row.map(({ score }) => score));
    flags.push(row.map(({ score, threshold }) => score >= threshold));
  }

  const t0Source = settings.sources[settings.t0_source];
  const t0Scores = Array.from(outputs[settings.t0_source].t0_scores.data);
  const t0Index = t0Position(t0Scores, t0Source.t0_prediction);
  const t0PresentScore = outputs[settings.t0_presence_source].t0_present.data[0];
  return {
    targetNames: names,
    scores,
    flags,
    t0Scores,
    t0Frame: t0Index + 1,
    t0PresentScore,
    t0Present: t0PresentScore >= settings.t0_presence_threshold,
  };
}

function sourceScore(settings, outputs, roiScores, label, frame) {
  const name = settings.label_sources[label];
  const source = settings.sources[name];
  const column = source.target_names.indexOf(label);
  if (name === ROI_SOURCE) {
    return { score: roiScores[frame], threshold: source.thresholds[column] };
  }
  const labelCount = source.target_names.length;
  const score = outputs[name].label_scores.data[frame * labelCount + column];
  return { score, threshold: source.thresholds[column] };
}

// select_t0_positions: the most likely frame, or the rounded expected frame.
function t0Position(t0Scores, mode) {
  if (mode === "expected") {
    const expected = t0Scores.reduce((sum, score, frame) => sum + score * frame, 0);
    return Math.min(Math.max(Math.round(expected), 0), t0Scores.length - 1);
  }
  return t0Scores.indexOf(Math.max(...t0Scores));
}

async function decode(photo) {
  const bitmap = await createImageBitmap(new Blob([photo], { type: "image/jpeg" }));
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const context = canvas.getContext("2d");
  context.drawImage(bitmap, 0, 0);
  bitmap.close();
  return context.getImageData(0, 0, canvas.width, canvas.height);
}

function imageTensor(values, count, size) {
  return new ort.Tensor("float32", values, [count, 3, size, size]);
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
  for (const [name, file] of Object.entries(files)) {
    sessions[name] = await ort.InferenceSession.create(file, {
      executionProviders: [IMAGE_MODELS.has(name) ? backend : "wasm"],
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
  const names = Object.keys(sizes);
  const total = names.reduce((sum, name) => sum + sizes[name], 0);
  let finished = 0;
  const files = {};
  for (const name of names) {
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
