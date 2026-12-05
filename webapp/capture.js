// Take one JPEG photo from the rear camera at a fixed interval.

const JPEG_QUALITY = 0.92;
// Training frames are 960 x 720; ask for a similar 4:3 size.
const PREFERRED_WIDTH = 1280;
const PREFERRED_HEIGHT = 960;

export async function openCamera(video) {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: {
      facingMode: { ideal: "environment" },
      width: { ideal: PREFERRED_WIDTH },
      height: { ideal: PREFERRED_HEIGHT },
    },
  });
  video.srcObject = stream;
  await video.play();
  return stream;
}

export function closeCamera(stream) {
  for (const track of stream?.getTracks() ?? []) {
    track.stop();
  }
}

// Photos are timed from the start, so a slow photo does not delay the rest.
// Each photo is kept as JPEG bytes in memory: on some Android phones Chrome
// cannot read back many large Blobs once it has moved them to disk.
export async function capturePhotos(video, { count, intervalMs, signal, onPhoto }) {
  const canvas = new OffscreenCanvas(1, 1);
  const context = canvas.getContext("2d");
  const start = performance.now();
  const photos = [];

  for (let index = 0; index < count; index++) {
    await waitUntil(start + index * intervalMs, signal);
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    context.drawImage(video, 0, 0);
    const jpeg = await canvas.convertToBlob({ type: "image/jpeg", quality: JPEG_QUALITY });
    photos.push(new Uint8Array(await jpeg.arrayBuffer()));
    onPhoto(index + 1);
  }
  return photos;
}

function waitUntil(time, signal) {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(signal.reason);
      return;
    }
    const timer = setTimeout(resolve, Math.max(0, time - performance.now()));
    signal.addEventListener(
      "abort",
      () => {
        clearTimeout(timer);
        reject(signal.reason);
      },
      { once: true },
    );
  });
}
