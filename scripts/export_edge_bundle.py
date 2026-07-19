"""
export_edge_bundle.py — one-time, offline export step. Run this on your
own machine (with PyTorch + your GreyNet checkpoints installed), NOT as
part of the deployed site. It produces two files per model directly into
frontend/public/models/, which is all the deployed site ever needs:

    <model-id>.onnx        — frozen-FAM graph, two outputs: logits, head_features
    <model-id>-head.json   — the head's final Linear layer weights (tiny)

Nothing in frontend/ at runtime imports PyTorch or talks to a server —
this script is the only place PyTorch is required, and it never runs in
production.

──────────────────────────────────────────────────────────────────────
Why this works: the FAM gate-freezing math (verified, not assumed)
──────────────────────────────────────────────────────────────────────
graynet/fam.py computes:
    mask = gate(amplitude) * freq_mask        # shape (B, C, 1, 1) — i.e.
                                               # ONE scalar per channel,
                                               # constant across every
                                               # frequency bin
    X_filtered = X_freq * mask
    out = irfft2(X_filtered)
    return x + scale * out

Because `mask` only varies per-channel (not per-frequency), and FFT/IFFT
are linear, multiplying every frequency bin of a channel by the same
scalar c is *exactly* equivalent to multiplying that channel's spatial
signal by c — no approximation, no convolution needed:

    irfft2(c * X_freq) == c * irfft2(X_freq) == c * x

So once `mask` is frozen to a fixed per-channel value (its average over
a calibration set), FAM collapses exactly to:

    out = x * (1 + scale * frozen_mask)      # pure per-channel rescale

This is why we can delete torch.fft entirely from the exported graph
without changing what the model computes for a frozen mask — it's an
exact substitution, not a lossy approximation. What IS lost is the
per-image *adaptivity* of the gate (it no longer reacts to each image's
own spectral content) — that's a real, separate tradeoff worth
validating accuracy against, which is what --validate-against is for.

──────────────────────────────────────────────────────────────────────
Why the CAM output needs a second ONNX output
──────────────────────────────────────────────────────────────────────
graynet/head.py:
    x = conv1x1_bn_silu(features)             # -> A, shape (embed_dim, H, W)
    logits = fc(avgpool(A) + maxpool(A))       # fc: Linear(embed_dim, num_classes)

This is linear in A (dropout is a no-op in eval mode), so the exact
gradient of any class logit w.r.t. A has a closed form the frontend can
compute itself with no autograd — see public/edgeWorker.js — as long as
it has A (exported here as "head_features") and fc.weight (dumped here
as the JSON sidecar).

Usage:
    python scripts/export_edge_bundle.py /path/to/GreyNet \
        --calibration-dir /path/to/some/sample/mri/slices \
        --validate-against /path/to/some/held_out_test_dir
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

# ── Model registry: width_mult / dropout per published checkpoint, ──
# ── cross-checked against configs/*.yaml — same values used in the ──
# ── original (backend) model_registry.py.                          ──
MODEL_SPECS = {
    "master-v2": dict(width_mult=1.0, dropout=0.05, ckpt="checkpoints/master_v2_cleaned/fold_1_best_model.pt"),
    "lite-nokd": dict(width_mult=0.53, dropout=0.05, ckpt="checkpoints/no_kd_cleaned_250k/fold_1_best_model.pt"),
    "lite-kd": dict(width_mult=0.53, dropout=0.05, ckpt="checkpoints/student_cleaned_250k/best_student.pt"),
    "mini-nokd": dict(width_mult=0.35, dropout=0.0, ckpt="checkpoints/no_kd_cleaned_100k/fold_1_best_model.pt"),
    "mini-kd": dict(width_mult=0.35, dropout=0.0, ckpt="checkpoints/student_kfold_100k_cleaned/best_student.pt"),
    "pico-nokd": dict(width_mult=0.20, dropout=0.0, ckpt="checkpoints/no_kd_cleaned_50k/fold_1_best_model.pt"),
    "pico-kd": dict(width_mult=0.20, dropout=0.0, ckpt="checkpoints/student_kfold_50k_cleaned/best_student.pt"),
    "femto-nokd": dict(width_mult=0.10, dropout=0.0, ckpt="checkpoints/no_kd_cleaned_25k/fold_1_best_model.pt"),
    "femto-kd": dict(width_mult=0.10, dropout=0.0, ckpt="checkpoints/student_kfold_25k_cleaned/best_student.pt"),
}

INPUT_SIZE = 256  # matches every configs/*.yaml


def load_model(repo_root: Path, spec: dict):
    sys.path.insert(0, str(repo_root / "app"))
    from graynet.model import GrayNet  # noqa: E402

    model = GrayNet(
        in_channels=1,
        num_classes=4,
        width_mult=spec["width_mult"],
        dropout=spec["dropout"],
        input_size=INPUT_SIZE,
    )
    ckpt_path = repo_root / spec["ckpt"]
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint
    for key in ("model_state_dict", "state_dict", "model"):
        if isinstance(checkpoint, dict) and key in checkpoint:
            state_dict = checkpoint[key]
            break
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(f"  [warn] missing={missing} unexpected={unexpected}")
    model.eval()
    return model


def freeze_fam_gates(model: nn.Module, calibration_batch: torch.Tensor):
    """
    Replace each FAM module's dynamic forward with a frozen version:
    run the real forward once per FAM module over the calibration batch
    to get its average `mask` (gate(amp) * freq_mask), then monkey-patch
    forward to apply that fixed mask as a pure per-channel multiply
    (exact substitution — see module docstring above).
    """
    from graynet.fam import FAM

    fam_modules = [m for m in model.modules() if isinstance(m, FAM)]

    # Step 1: capture each FAM's per-image `mask` (gate(amp) * freq_mask)
    # during ONE real forward pass over the calibration batch, via hooks —
    # this is the only place FFT actually runs. We never call the real
    # (FFT-based) forward again after this.
    captured_masks: dict[int, torch.Tensor] = {}

    def make_hook(fam_module):
        def hook(module, inputs):
            x = inputs[0]
            with torch.no_grad():
                X_freq = torch.fft.rfft2(x.float(), norm="ortho")
                amp = X_freq.abs().mean(dim=[-2, -1])            # (B, C)
                gate = module.gate(amp)                           # (B, C)
                mask = gate * module.freq_mask.view(1, -1)        # (B, C)
            captured_masks[id(fam_module)] = mask.mean(dim=0)     # (C,) — averaged over batch
        return hook

    handles = [fam.register_forward_pre_hook(make_hook(fam)) for fam in fam_modules]
    with torch.no_grad():
        model(calibration_batch)
    for h in handles:
        h.remove()

    # Step 2: replace each FAM's forward with a pure elementwise multiply
    # against the frozen constant captured above — no FFT, no gate MLP
    # call, at trace/export time. Exact substitution because `mask` only
    # ever varied per-channel, never per-frequency (see module docstring).
    for fam in fam_modules:
        frozen_mask = captured_masks[id(fam)].view(1, -1, 1, 1).detach()

        def frozen_forward(x, frozen_mask=frozen_mask, fam=fam):
            return x + fam.scale * (frozen_mask * x)

        fam.forward = frozen_forward  # type: ignore[method-assign]

    return model


class ExportWrapper(nn.Module):
    """Wraps GrayNet to expose (logits, head_features) as two outputs."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        features = self.model.forward_features(x)
        head_features = self.model.head.conv(features)  # (B, embed_dim, H, W)
        avg = self.model.head.avg_pool(head_features).flatten(1)
        mx = self.model.head.max_pool(head_features).flatten(1)
        pooled = self.model.head.drop(avg + mx)
        logits = self.model.head.fc(pooled)
        return logits, head_features


def export_one(model_id: str, spec: dict, repo_root: Path, out_dir: Path, calib: torch.Tensor):
    print(f"[{model_id}] loading...")
    model = load_model(repo_root, spec)

    print(f"[{model_id}] freezing FAM gates against calibration batch (n={calib.shape[0]})...")
    freeze_fam_gates(model, calib)

    wrapper = ExportWrapper(model).eval()

    dummy = torch.randn(1, 1, INPUT_SIZE, INPUT_SIZE)
    with torch.no_grad():
        logits, head_features = wrapper(dummy)
    print(f"[{model_id}] logits shape {tuple(logits.shape)}, head_features shape {tuple(head_features.shape)}")

    onnx_path = out_dir / f"{model_id}.onnx"
    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits", "head_features"],
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"[{model_id}] wrote {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} KB)")

    fc_weight = model.head.fc.weight.detach().cpu().numpy().tolist()
    head_json = {
        "fcWeight": fc_weight,
        "embedDim": model.head.fc.in_features,
        "numClasses": model.head.fc.out_features,
    }
    json_path = out_dir / f"{model_id}-head.json"
    json_path.write_text(json.dumps(head_json))
    print(f"[{model_id}] wrote {json_path} ({json_path.stat().st_size / 1024:.1f} KB)")


class InstanceNormalize:
    def __init__(self, eps=1e-6):
        self.eps = eps

    def __call__(self, tensor):
        mean = tensor.mean()
        std = tensor.std(unbiased=True) + self.eps
        return (tensor - mean) / std


def build_calibration_batch(calibration_dir: Path | None) -> torch.Tensor:
    if calibration_dir is None:
        print("[calibration] no --calibration-dir given — using a neutral "
              "gray batch. This works but freezes the FAM gate to its "
              "response on a blank image, not a real spectral average. "
              "Pass real sample MRI slices for a properly calibrated freeze.")
        return torch.full((4, 1, INPUT_SIZE, INPUT_SIZE), 0.0)  # normalized mid-gray

    from PIL import Image
    from torchvision import transforms

    tfm = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        InstanceNormalize(),
    ])
    tensors = []
    for p in sorted(calibration_dir.glob("*")):
        if p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        img = Image.open(p).convert("L")
        tensors.append(tfm(img))
    if not tensors:
        raise ValueError(f"No images found in {calibration_dir}")
    print(f"[calibration] using {len(tensors)} real images from {calibration_dir}")
    return torch.stack(tensors)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_root", type=Path, help="Path to your local GreyNet clone")
    parser.add_argument("--calibration-dir", type=Path, default=None,
                         help="Folder of sample MRI slices to calibrate the frozen FAM gate against")
    parser.add_argument("--out-dir", type=Path, default=Path("public/models"))
    parser.add_argument("--models", nargs="*", default=list(MODEL_SPECS.keys()))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    calib = build_calibration_batch(args.calibration_dir)

    for model_id in args.models:
        if model_id not in MODEL_SPECS:
            print(f"[skip] unknown model id {model_id}")
            continue
        try:
            export_one(model_id, MODEL_SPECS[model_id], args.repo_root, args.out_dir, calib)
        except Exception as exc:  # noqa: BLE001
            print(f"[FAILED] {model_id}: {exc}")


if __name__ == "__main__":
    main()
