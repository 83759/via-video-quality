// Screens: start, recording, analysis, and results.

import { zipSync } from "https://cdn.jsdelivr.net/npm/fflate@0.8.3/esm/browser.js";

import { capturePhotos, closeCamera, openCamera } from "./capture.js";
import { analysePhotos, loadModels } from "./model.js";

const PHOTO_COUNT = 120;
const PHOTO_INTERVAL_MS = 1000;
const LABEL_NAMES = {
  blurry: "Blurry",
  roi: "Cervix not in view (ROI)",
  reflections: "Reflections",
  blood: "Blood",
  occlusion: "Occlusion",
};

const $ = (id) => document.getElementById(id);
const screens = ["start-screen", "record-screen", "process-screen", "result-screen"];

let models;
let recording;
let photos = [];
let photoUrl;
let result;

main();

function main() {
  isolateForThreads();
  $("start-button").addEventListener("click", record);
  $("stop-button").addEventListener("click", () => recording?.abort());
  $("new-button").addEventListener("click", () => show("start-screen"));
  $("save-photos-button").addEventListener("click", savePhotos);
  $("save-results-button").addEventListener("click", saveResults);
  $("retry-button").addEventListener("click", prepareModels);
  prepareModels();
}

// Recording starts only once the models are loaded, so a failed download
// never costs a two-minute recording.
async function prepareModels() {
  hideError();
  $("start-button").disabled = true;
  $("retry-button").hidden = true;
  $("model-status").textContent = "Loading models…";
  $("model-progress").value = 0;
  $("model-progress").hidden = false;

  try {
    models = await loadModels((fraction) => {
      $("model-progress").value = fraction;
    });
    const device = models.backend === "webgpu" ? "GPU" : "CPU";
    $("model-status").textContent = `Models ready (runs on the phone ${device})`;
    $("start-button").disabled = false;
  } catch (error) {
    $("model-status").textContent = "";
    $("retry-button").hidden = false;
    showError(error);
  } finally {
    $("model-progress").hidden = true;
  }
}

// The service worker adds the headers that allow multithreaded inference. On
// the first visit it takes control after the page has loaded, so the page
// reloads once if it is still on the start screen. Startup never waits for
// this: without isolation the models run single-threaded.
function isolateForThreads() {
  if (!("serviceWorker" in navigator)) {
    return;
  }
  if (!self.crossOriginIsolated && !navigator.serviceWorker.controller) {
    navigator.serviceWorker.addEventListener(
      "controllerchange",
      () => {
        if (!$("start-screen").hidden) {
          location.reload();
        }
      },
      { once: true },
    );
  }
  navigator.serviceWorker.register("sw.js").catch((error) => console.warn(error));
}

async function record() {
  hideError();
  let stream;
  let wakeLock;
  recording = new AbortController();
  try {
    show("record-screen");
    $("record-count").textContent = `0 / ${PHOTO_COUNT}`;
    stream = await openCamera($("preview"));
    wakeLock = await navigator.wakeLock?.request("screen").catch(() => null);

    const captured = await capturePhotos($("preview"), {
      count: PHOTO_COUNT,
      intervalMs: PHOTO_INTERVAL_MS,
      signal: recording.signal,
      onPhoto: (count) => {
        $("record-count").textContent = `${count} / ${PHOTO_COUNT}`;
      },
    });
    closeCamera(stream);
    photos = captured;
    await analyse();
  } catch (error) {
    show("start-screen");
    if (error?.name !== "AbortError") {
      showError(error);
    }
  } finally {
    closeCamera(stream);
    wakeLock?.release();
    recording = null;
  }
}

async function analyse() {
  show("process-screen");
  $("process-progress").value = 0;
  $("process-status").textContent = "";

  const start = performance.now();
  result = await analysePhotos(models, photos, (done, total) => {
    const secondsLeft = ((performance.now() - start) / done) * (total - done) / 1000;
    $("process-progress").value = done / total;
    $("process-status").textContent = `Photo ${done} of ${total}, about ${Math.ceil(secondsLeft)} s left`;
  });
  showResults();
}

function showResults() {
  const { targetNames, flags, t0Scores, t0Frame, t0Present, t0PresentScore } = result;
  const goodFrames = flags.filter((row) => !row.includes(true)).length;
  const summary = [
    ["Good frames (no defect)", `${goodFrames} / ${flags.length}`],
    ...targetNames.map((name, label) => [
      labelName(name),
      `${flags.filter((row) => row[label]).length} frames`,
    ]),
    // Two separate models: t0_event says whether acetic acid was applied
    // during the recording, t0_loc says at which frame.
    ["t0 in video?", `${t0Present ? "yes" : "no"} (p = ${t0PresentScore.toFixed(2)})`],
    ["t0 frame", `${t0Present ? "" : "if any, "}frame ${t0Frame} (p = ${t0Scores[t0Frame - 1].toFixed(2)})`],
  ];
  $("summary").replaceChildren(
    ...summary.flatMap(([name, value]) => [element("span", name), element("span", value, "value")]),
  );

  const rows = targetNames.map((name, label) => ({
    title: labelName(name),
    marked: (frame) => flags[frame][label],
    className: "flagged",
  }));
  rows.push({
    title: t0Present ? "t0" : "t0 (not in video)",
    marked: (frame) => frame === t0Frame - 1,
    className: t0Present ? "t0" : "t0-absent",
  });
  $("timeline").replaceChildren(...rows.flatMap(timelineRow));

  $("frame-view").hidden = true;
  show("result-screen");
}

function timelineRow({ title, marked, className }) {
  const row = element("div", "", "timeline-row");
  for (let frame = 0; frame < result.flags.length; frame++) {
    const cell = element("span", "", marked(frame) ? className : "");
    cell.dataset.frame = frame;
    cell.addEventListener("click", () => selectFrame(frame));
    row.append(cell);
  }
  return [element("div", title, "timeline-label"), row];
}

function selectFrame(frame) {
  for (const cell of document.querySelectorAll(".timeline-row span")) {
    cell.classList.toggle("selected", Number(cell.dataset.frame) === frame);
  }
  const { targetNames, scores, flags, t0Scores } = result;
  const lines = targetNames.map((name, label) => {
    const mark = flags[frame][label] ? "  ← flagged" : "";
    return `${labelName(name)}: ${scores[frame][label].toFixed(2)}${mark}`;
  });
  lines.push(`t0 probability: ${t0Scores[frame].toFixed(3)}`);

  // Only the shown photo becomes a Blob; see capturePhotos.
  if (photoUrl) {
    URL.revokeObjectURL(photoUrl);
  }
  photoUrl = URL.createObjectURL(new Blob([photos[frame]], { type: "image/jpeg" }));
  $("frame-image").src = photoUrl;
  $("frame-caption").textContent = `Frame ${frame + 1}\n${lines.join("\n")}`;
  $("frame-view").hidden = false;
}

function savePhotos() {
  const files = {};
  for (const [index, photo] of photos.entries()) {
    files[photoName(index)] = [photo, { level: 0 }];
  }
  if (result) {
    files["results.csv"] = new TextEncoder().encode(resultsCsv());
  }
  download(new Blob([zipSync(files)], { type: "application/zip" }), `recording_${timestamp()}.zip`);
}

function saveResults() {
  download(new Blob([resultsCsv()], { type: "text/csv" }), `results_${timestamp()}.csv`);
}

function resultsCsv() {
  const { targetNames, scores, flags, t0Scores, t0Frame, t0Present, t0PresentScore } = result;
  const header = [
    "frame",
    "photo",
    ...targetNames.flatMap((name) => [`${name}_score`, name]),
    "t0_probability",
    "t0",
    "t0_recorded_probability",
    "t0_recorded",
  ];
  const lines = scores.map((row, frame) => [
    frame + 1,
    photoName(frame),
    ...row.flatMap((score, label) => [score.toFixed(6), Number(flags[frame][label])]),
    t0Scores[frame].toFixed(6),
    Number(frame === t0Frame - 1),
    t0PresentScore.toFixed(6),
    Number(t0Present),
  ]);
  return [header, ...lines].map((line) => line.join(",")).join("\n") + "\n";
}

function labelName(name) {
  return LABEL_NAMES[name] ?? name;
}

function photoName(index) {
  return `frame_${String(index + 1).padStart(3, "0")}.jpg`;
}

function download(blob, name) {
  const link = element("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60_000);
}

function show(id) {
  for (const screen of screens) {
    $(screen).hidden = screen !== id;
  }
}

function showError(error) {
  console.error(error);
  $("error").textContent = error?.message ?? String(error);
  $("error").hidden = false;
}

function hideError() {
  $("error").hidden = true;
}

function element(tag, text = "", className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) {
    node.className = className;
  }
  return node;
}

function timestamp() {
  return new Date().toISOString().slice(0, 19).replaceAll(":", "-");
}
