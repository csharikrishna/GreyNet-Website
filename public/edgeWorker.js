/**
 * edgeWorker.js — 100% on-device inference. No network calls after the
 * model files are cached. Runs on a separate OS thread via Web Worker.
 *
 * Preprocessing:
 *   Per-image InstanceNormalize — computes the mean and std of each
 *   individual grayscale image and normalizes to zero-mean unit-variance.
 *   This matches the backend's training pipeline exactly (see
 *   backend/app/main.py InstanceNormalize class and
 *   scripts/export_edge_bundle.py calibration transform).
 *
 * Grad-CAM:
 *   Computed as a standard weighted-activation CAM in a single forward
 *   pass. The ONNX export exposes the head's pre-pool feature map A
 *   (named "head_features") alongside the logits, and a small per-model
 *   JSON sidecar contains the final Linear layer weights W.
 *
 *   CAM_c(h,w) = ReLU( sum_k  W[c,k] * A_k(h,w) )
 *
 *   This is equivalent to standard Grad-CAM up to a constant factor
 *   because GrayNet's head is linear in A (conv1x1 → BN → SiLU →
 *   dual-pool → fc). The constant factor cancels out during the
 *   min-max normalization applied when rendering the heatmap.
 *
 *   See scripts/export_edge_bundle.py for the export step that produces
 *   both outputs. Without them, this file falls back to prediction-only
 *   (see camAvailable handling below).
 */

import * as ort from "/ort.min.mjs";

ort.env.wasm.wasmPaths = "/";
// We must restrict numThreads to 1. Because we cache up to 5 InferenceSessions 
// in memory concurrently, setting this to hardwareConcurrency (e.g. 12) would 
// spawn 60+ nested Web Workers, hitting Chrome's worker limits and causing 
// the inference engine to hang indefinitely. Since edgeWorker is already off 
// the main thread, a single WASM thread is safe and fast.
ort.env.wasm.numThreads = 1;

const CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"];

const sessionCache = new Map();
const headWeightsCache = new Map();

async function getSession(modelId) {
  if (sessionCache.has(modelId)) return sessionCache.get(modelId);
  const session = await ort.InferenceSession.create(`/models/${modelId}.onnx`, {
    executionProviders: ["wasm"],
  });
  sessionCache.set(modelId, session);
  return session;
}

// The head weights sidecar is tiny (num_classes x embed_dim floats —
// a few KB even for the largest model) so it's fetched, not bundled
// into the ONNX graph, to keep the graph export simple.
async function getHeadWeights(modelId) {
  if (headWeightsCache.has(modelId)) return headWeightsCache.get(modelId);
  try {
    const res = await fetch(`/models/${modelId}-head.json`);
    if (!res.ok) throw new Error(`${res.status}`);
    const json = await res.json();
    headWeightsCache.set(modelId, json); // { fcWeight: number[][], embedDim, numClasses }
    return json;
  } catch (err) {
    headWeightsCache.set(modelId, null);
    return null;
  }
}

function softmax(logits) {
  const maxLogit = Math.max(...logits);
  const scores = Array.from(logits).map((l) => Math.exp(l - maxLogit));
  const sum = scores.reduce((a, b) => a + b, 0);
  return scores.map((s) => s / sum);
}

// Matches the backend's InstanceNormalize: grayscale via ITU-R 601-2 luma
// weights (same coefficients torchvision's Grayscale uses), then per-image
// zero-mean unit-variance normalization (Bessel-corrected std, eps=1e-6).
function preprocessToTensor(imageData, width, height) {
  const n = width * height;
  const floatData = new Float32Array(n);

  let sum = 0;
  for (let i = 0; i < n; i++) {
    const r = imageData[i * 4];
    const g = imageData[i * 4 + 1];
    const b = imageData[i * 4 + 2];
    const gray = (r * 0.299 + g * 0.587 + b * 0.114) / 255.0;
    floatData[i] = gray;
    sum += gray;
  }
  
  const mean = sum / n;
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const diff = floatData[i] - mean;
    varSum += diff * diff;
  }
  
  // Use PyTorch's default unbiased std (Bessel's correction n-1)
  const std = Math.sqrt(varSum / (n - 1 > 0 ? n - 1 : 1)) + 1e-6;

  for (let i = 0; i < n; i++) {
    floatData[i] = (floatData[i] - mean) / std;
  }

  return new ort.Tensor("float32", floatData, [1, 1, width, height]);
}

/**
 * Exact closed-form CAM for GrayNet's dual-pool linear head.
 * featureMap: Float32Array, shape (embedDim, Hf, Wf), row-major per channel.
 * fcWeight: number[numClasses][embedDim]
 * Returns a Float32Array of shape (Hf, Wf), un-normalized, ReLU'd.
 */
function computeExactCAM(featureMap, embedDim, hf, wf, fcWeight, classIdx) {
  const spatial = hf * wf;
  const cam = new Float32Array(spatial);
  const wRow = fcWeight[classIdx]; // length embedDim

  for (let k = 0; k < embedDim; k++) {
    const base = k * spatial;
    const w = wRow[k];
    for (let p = 0; p < spatial; p++) {
      cam[p] += w * featureMap[base + p];
    }
  }

  for (let p = 0; p < spatial; p++) cam[p] = Math.max(0, cam[p]);
  return cam;
}

self.onmessage = async (e) => {
  const { type, modelId, imageData, width, height } = e.data;
  if (type !== "infer") return;

  try {
    const startTime = performance.now();

    self.postMessage({ type: "progress", stage: 1, message: `Loading ${modelId}...` });
    const [session, headWeights] = await Promise.all([
      getSession(modelId),
      getHeadWeights(modelId),
    ]);

    self.postMessage({ type: "progress", stage: 2, message: "Running forward pass..." });
    const tensor = preprocessToTensor(imageData, width, height);
    const outputNames = session.outputNames;
    const hasFeatureOutput = outputNames.includes("head_features");

    const results = await session.run({ input: tensor });
    const logitsTensor = results.logits ?? results[outputNames[0]];
    const probabilities = softmax(logitsTensor.data);
    const maxIdx = probabilities.indexOf(Math.max(...probabilities));

    const classProbs = {};
    probabilities.forEach((prob, idx) => {
      classProbs[CLASS_NAMES[idx]] = prob;
    });

    let camGrid = null;
    let camSize = 0;
    if (hasFeatureOutput && headWeights?.fcWeight) {
      self.postMessage({ type: "progress", stage: 3, message: "Computing exact CAM..." });
      const featTensor = results.head_features;
      const [, embedDim, hf, wf] = featTensor.dims;
      const cam = computeExactCAM(
        featTensor.data,
        embedDim,
        hf,
        wf,
        headWeights.fcWeight,
        maxIdx
      );
      camGrid = Array.from(cam);
      camSize = hf; // assumes square feature map, true for all GrayNet configs (input_size divisible by 16)
    } else {
      self.postMessage({
        type: "progress",
        stage: 3,
        message: "CAM unavailable for this model (re-export needed)",
      });
    }

    const endTime = performance.now();

    self.postMessage({
      type: "result",
      modelId,
      label: CLASS_NAMES[maxIdx],
      confidence: probabilities[maxIdx],
      latencyMs: endTime - startTime,
      classProbs,
      camGrid,
      camSize,
      camAvailable: camGrid !== null,
    });
  } catch (err) {
    self.postMessage({ type: "error", message: err?.message || "Worker inference failed" });
  }
};
