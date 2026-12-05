// Turn a photo into the 224 x 224 model inputs the way the Python pipeline does.
//
// The browser's own image scaling does not antialias like PIL, and blur
// detection is sensitive to the difference, so resizing reproduces PIL's
// separable resampling (Pillow's Resample.c) instead. Images are ImageData-like
// { width, height, data } with RGBA bytes; alpha is ignored.

const BICUBIC = {
  support: 2,
  weight(x) {
    // Pillow's bicubic kernel with a = -0.5.
    const a = -0.5;
    x = Math.abs(x);
    if (x < 1) {
      return ((a + 2) * x - (a + 3)) * x * x + 1;
    }
    if (x < 2) {
      return (((x - 5) * x + 8) * x - 4) * a;
    }
    return 0;
  },
};

const BILINEAR = {
  support: 1,
  weight(x) {
    x = Math.abs(x);
    return x < 1 ? 1 - x : 0;
  },
};

// Frame encoder input, as torchvision Resize(size, BICUBIC) then CenterCrop(size).
export function croppedPixels(image, size) {
  const { width, height } = image;
  const shorter = Math.min(width, height);
  const resizedWidth = width === shorter ? size : Math.trunc((size * width) / shorter);
  const resizedHeight = height === shorter ? size : Math.trunc((size * height) / shorter);
  const resized = resize(image, resizedWidth, resizedHeight, BICUBIC);

  const left = pythonRound((resizedWidth - size) / 2);
  const top = pythonRound((resizedHeight - size) / 2);
  return planar(resized, size, left, top);
}

// ROI input, as LetterboxFrames.preprocess: fit the whole frame, pad with black.
export function letterboxedPixels(image, size) {
  const { width, height } = image;
  const scale = size / Math.max(width, height);
  const resizedWidth = Math.max(1, pythonRound(width * scale));
  const resizedHeight = Math.max(1, pythonRound(height * scale));
  const resized = resize(image, resizedWidth, resizedHeight, BILINEAR);

  const left = Math.floor((size - resizedWidth) / 2);
  const top = Math.floor((size - resizedHeight) / 2);
  return planar(resized, size, -left, -top);
}

// Pillow resizes horizontally, then vertically, rounding to 8 bits after each pass.
function resize(image, width, height, filter) {
  let result = image;
  if (width !== image.width) {
    result = resamplePass(result, width, filter, true);
  }
  if (height !== image.height) {
    result = resamplePass(result, height, filter, false);
  }
  return result;
}

function resamplePass(image, outputSize, filter, horizontal) {
  const inputSize = horizontal ? image.width : image.height;
  const { starts, counts, weights, taps } = coefficients(inputSize, outputSize, filter);
  const width = horizontal ? outputSize : image.width;
  const height = horizontal ? image.height : outputSize;
  const input = image.data;
  const output = new Uint8ClampedArray(width * height * 4);
  // Distance in bytes between neighbours along the resampled axis.
  const step = horizontal ? 4 : image.width * 4;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const out = horizontal ? x : y;
      const start = starts[out];
      const base = horizontal ? (y * image.width + start) * 4 : (start * image.width + x) * 4;
      let red = 0;
      let green = 0;
      let blue = 0;
      for (let tap = 0; tap < counts[out]; tap++) {
        const weight = weights[out * taps + tap];
        const offset = base + tap * step;
        red += input[offset] * weight;
        green += input[offset + 1] * weight;
        blue += input[offset + 2] * weight;
      }
      const target = (y * width + x) * 4;
      // Uint8ClampedArray rounds and clamps like Pillow's clip8.
      output[target] = red;
      output[target + 1] = green;
      output[target + 2] = blue;
    }
  }
  return { width, height, data: output };
}

function coefficients(inputSize, outputSize, filter) {
  const scale = inputSize / outputSize;
  const filterScale = Math.max(scale, 1);
  const support = filter.support * filterScale;
  const taps = Math.ceil(support) * 2 + 1;
  const starts = new Int32Array(outputSize);
  const counts = new Int32Array(outputSize);
  const weights = new Float64Array(outputSize * taps);

  for (let out = 0; out < outputSize; out++) {
    const center = (out + 0.5) * scale;
    const start = Math.max(Math.trunc(center - support + 0.5), 0);
    const count = Math.min(Math.trunc(center + support + 0.5), inputSize) - start;
    let total = 0;
    for (let tap = 0; tap < count; tap++) {
      const weight = filter.weight((tap + start - center + 0.5) / filterScale);
      weights[out * taps + tap] = weight;
      total += weight;
    }
    for (let tap = 0; tap < count; tap++) {
      weights[out * taps + tap] = total ? weights[out * taps + tap] / total : 0;
    }
    starts[out] = start;
    counts[out] = count;
  }
  return { starts, counts, weights, taps };
}

// Copy a size x size window starting at (left, top) to planar RGB floats from
// 0 to 255; pixels outside the image stay black.
function planar(image, size, left, top) {
  const area = size * size;
  const values = new Float32Array(3 * area);
  for (let y = 0; y < size; y++) {
    const sourceY = y + top;
    if (sourceY < 0 || sourceY >= image.height) {
      continue;
    }
    for (let x = 0; x < size; x++) {
      const sourceX = x + left;
      if (sourceX < 0 || sourceX >= image.width) {
        continue;
      }
      const source = (sourceY * image.width + sourceX) * 4;
      const target = y * size + x;
      values[target] = image.data[source];
      values[area + target] = image.data[source + 1];
      values[2 * area + target] = image.data[source + 2];
    }
  }
  return values;
}

// Python's round(): halves go to the even neighbour.
function pythonRound(value) {
  const floor = Math.floor(value);
  const fraction = value - floor;
  if (fraction !== 0.5) {
    return Math.round(value);
  }
  return floor % 2 === 0 ? floor : floor + 1;
}
