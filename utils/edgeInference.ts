/**
 * edgeInference.ts — Main-thread wrapper for the Web Worker inference
 * engine. Does NOT import onnxruntime-web itself; all model execution
 * happens inside public/edgeWorker.js on a separate OS thread so the UI
 * never freezes, even on the largest checkpoint.
 */

export interface EdgeInferenceResult {
  modelId: string;
  label: string;
  confidence: number;
  latencyMs: number;
  classProbs: Record<string, number>;
  camGrid: number[] | null;
  camSize: number;
  camAvailable: boolean;
}

export type ProgressCallback = (stage: number, message: string) => void;

let worker: Worker | null = null;

function getWorker(): Worker {
  if (!worker) {
    worker = new Worker("/edgeWorker.js", { type: "module" });
  }
  return worker;
}

export function runEdgeInference(
  modelId: string,
  imageData: Uint8ClampedArray,
  width: number,
  height: number,
  onProgress?: ProgressCallback
): Promise<EdgeInferenceResult> {
  return new Promise((resolve, reject) => {
    const w = getWorker();

    const handler = (e: MessageEvent) => {
      const msg = e.data;

      if (msg.type === "progress" && onProgress) {
        onProgress(msg.stage, msg.message);
      }

      if (msg.type === "result") {
        w.removeEventListener("message", handler);
        resolve({
          modelId: msg.modelId,
          label: msg.label,
          confidence: msg.confidence,
          latencyMs: msg.latencyMs,
          classProbs: msg.classProbs,
          camGrid: msg.camGrid,
          camSize: msg.camSize,
          camAvailable: msg.camAvailable,
        });
      }

      if (msg.type === "error") {
        w.removeEventListener("message", handler);
        reject(new Error(msg.message));
      }
    };

    w.addEventListener("message", handler);
    w.postMessage({ type: "infer", modelId, imageData, width, height });
  });
}

/**
 * Renders the exact-CAM grid (typically 16x16 — GrayNet downsamples by
 * 16x total, so a 256px input yields a 16x16 feature map) into a
 * transparent heatmap overlay at the target display size.
 */
export function renderCamToBase64(
  camGrid: number[],
  gridSize: number,
  displaySize: number
): string {
  let maxVal = 1e-6;
  for (const v of camGrid) if (v > maxVal) maxVal = v;
  const step = displaySize / gridSize;

  const canvas = document.createElement("canvas");
  canvas.width = displaySize;
  canvas.height = displaySize;
  const ctx = canvas.getContext("2d")!;
  ctx.clearRect(0, 0, displaySize, displaySize);

  for (let y = 0; y < gridSize; y++) {
    for (let x = 0; x < gridSize; x++) {
      const normalized = camGrid[y * gridSize + x] / maxVal;
      if (normalized > 0.06) {
        const intensity = Math.pow(normalized, 0.75);
        const hue = 48 - intensity * 48; // amber (low) -> signal teal-ish (high)
        ctx.fillStyle = `hsla(${hue}, 100%, 52%, ${0.15 + intensity * 0.6})`;
        ctx.fillRect(x * step, y * step, step, step);
      }
    }
  }

  const smoothCanvas = document.createElement("canvas");
  smoothCanvas.width = displaySize;
  smoothCanvas.height = displaySize;
  const smoothCtx = smoothCanvas.getContext("2d")!;
  smoothCtx.filter = "blur(10px)";
  smoothCtx.drawImage(canvas, 0, 0);

  return smoothCanvas.toDataURL();
}
