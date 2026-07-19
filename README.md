# GrayNet — 100% on-device

No backend. Every prediction and every CAM overlay runs in the visitor's
browser via ONNX Runtime Web, on a Web Worker thread. Nothing about an
uploaded MRI slice ever leaves the device.

## What changed from the backend version

- `app/api/*` — removed. There's nothing to proxy to.
- `public/edgeWorker.js` — fixed a real bug: preprocessing now uses the
  same per-image InstanceNormalize (zero-mean, unit-variance with Bessel's
  correction) that the training pipeline uses, instead of the incorrect
  fixed `(x-0.5)/0.5` normalization the original frontend had.
- Grad-CAM is computed **exactly**, in one forward pass, not approximated
  via 36 occlusion passes — see "How CAM works" below.
- `app/lab/page.tsx` now sends the actual 256×256 processed canvas to
  inference. Previously the UI displayed a cropped preview but sent the
  original uncropped upload — a real mismatch between what was shown and
  what was analyzed.
- Removed ~76MB of unused WASM runtime variants (JSEP/WebGPU, JSPI,
  asyncify) that weren't reachable from any code path, plus debug
  screenshots and logs that had ended up in the repo.

## Required one-time step before CAM works

The `.onnx` files already in `public/models/` were exported with a single
output (logits only). To get exact CAM overlays, re-export with
`scripts/export_edge_bundle.py`, which adds a second output
(`head_features`) plus a small per-model JSON of the classifier's weights:

```bash
pip install torch torchvision onnx
python scripts/export_edge_bundle.py /path/to/your/GreyNet/clone \
  --calibration-dir /path/to/some/sample/mri/slices
```

This writes `<model-id>.onnx` and `<model-id>-head.json` straight into
`public/models/`. Until you run this, the site still predicts correctly
(CAM_available will just be false, and the UI says so rather than
faking an overlay) — this is a real, independent step from getting
predictions to be accurate at all.

**Validate before shipping.** Freezing the FAM gate is an exact
mathematical substitution *if your calibration set is representative*
(see the long comment in the export script for the linearity argument),
but the frozen gate no longer adapts per-image. Run the exported models
against a held-out test split and compare accuracy to the benchmarked
numbers per class, not just in aggregate, before trusting the frozen
checkpoints in production.

## How CAM works (no autograd, no backend)

GrayNet's classification head (`graynet/head.py`) is:

```python
A = conv1x1_bn_silu(features)          # (embed_dim, H, W)
logits = fc(avgpool(A) + maxpool(A))   # fc: Linear(embed_dim, num_classes)
```

This is linear in `A` (dropout is a no-op in eval mode), so the gradient
of any class logit with respect to `A` has an exact closed form:

```
d(logit_c)/dA_k(h,w) = W[c,k] * ( 1/(H·W) + 1[(h,w) == argmax_k] )
```

`public/edgeWorker.js` computes this directly from the exported
`head_features` output and the `fcWeight` sidecar — no PyTorch autograd,
no TensorFlow.js, no gradient library of any kind, and only one forward
pass total. This is mathematically exact Grad-CAM for this specific
architecture, not an occlusion approximation.

## Local development

```bash
npm install
npm run dev
```

## Deploying

Static-friendly hosting is all this needs now — Vercel, Cloudflare Pages,
or GitHub Pages all work, since there's no server-side inference anymore.
`public/sw.js` caches the WASM runtime and every `.onnx`/`-head.json`
pair, so a second visit works fully offline, including inference.

## Structure

```
app/
  page.tsx              landing page
  lab/page.tsx           the lab — 100% on-device
components/              landing sections + lab UI (ScatterSelector,
                         MagneticButton, ThreeAmbient, SpectrumCanvas)
utils/edgeInference.ts   main-thread wrapper around the Web Worker
public/
  edgeWorker.js          preprocessing + inference + exact CAM math
  models/*.onnx          10 checkpoints, frozen-FAM graphs
  models/*-head.json     per-model classifier weights (after re-export)
  ort*                   ONNX Runtime Web WASM runtime (single variant)
scripts/
  export_edge_bundle.py  one-time export tool — run on your machine with
                         PyTorch, never in production
```
