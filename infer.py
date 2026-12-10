#!/usr/bin/env python
# Copyright (C) 2026 Nguyen Phuoc Dien, Nguyen Hong Tuyet Quynh, Nguyen Ngoc Le.
# SPDX-License-Identifier: GPL-3.0-or-later
"""RepViT-BTS inference demo: RGB image(s) -> metric depth (NYU Depth V2 model, 0-10 m).

Examples
--------
    python infer.py examples/nyu_bathroom_00045.jpg
    python infer.py path/to/folder --flip-tta --device cuda --save-npy
"""

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from repvit_bts import RepViTBTS

# Released inference-only weights (state_dict + metadata, no optimizer state).
WEIGHTS_NAME = "repvit_bts_nyu_b_s20261121_ema.pth"
WEIGHTS_SHA256 = "1f97ffd272d6ce4436f0f06ee480d0c85dfbe43a48ce1f98bbc1896cc1b2f372"
WEIGHTS_URL = "https://github.com/NguyenPhuocDien/repvit-bts-depth/releases/download/v1.0.0/" + WEIGHTS_NAME
DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "weights" / WEIGHTS_NAME

MODEL_MAX_DEPTH = 10.0           # sigmoid output scale used in training (NYU); do not change
NYU_INPUT_HW = (480, 640)        # full NYU frame, the resolution used for the paper's NYU test numbers
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def resolve_checkpoint(path, verify):
    path = Path(path)
    if not path.is_file():
        if path != DEFAULT_CHECKPOINT:
            sys.exit(f"Checkpoint not found: {path}")
        print(f"Checkpoint not found, downloading {WEIGHTS_URL}")
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            torch.hub.download_url_to_file(WEIGHTS_URL, str(path), progress=True)
        except Exception as exc:  # e.g. no network, or the release is not publicly accessible
            sys.exit(f"Download failed ({exc}).\nDownload {WEIGHTS_NAME} from the GitHub Release page "
                     f"and place it at {path}, or pass --checkpoint.")
    if verify:
        digest = sha256_of(path)
        if digest != WEIGHTS_SHA256:
            sys.exit(f"SHA-256 mismatch for {path}\n  expected {WEIGHTS_SHA256}\n  got      {digest}\n"
                     "Use --no-verify only for weights you trust.")
    return path


def load_model(checkpoint, device):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    model = RepViTBTS(max_depth=MODEL_MAX_DEPTH)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}


def parse_size(text):
    if text == "native":
        return None
    h, w = (int(v) for v in text.lower().split("x"))
    if h % 32 or w % 32:
        raise argparse.ArgumentTypeError("height and width must be multiples of 32")
    return h, w


def preprocess(img, size):
    """PIL RGB -> normalised (1, 3, H, W) float tensor. size=None keeps the image size, rounded to /32."""
    if size is None:
        w, h = img.size
        size = (max(32, round(h / 32) * 32), max(32, round(w / 32) * 32))
    if img.size != (size[1], size[0]):
        img = img.resize((size[1], size[0]), Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(((arr - MEAN) / STD).transpose(2, 0, 1)).float()[None]


@torch.no_grad()
def predict(model, x, flip_tta=False):
    """Depth in metres, shape (1, 1, H, W). flip-TTA = mean of f(x) and flip(f(flip(x)))."""
    depth = model(x)
    if flip_tta:
        depth = 0.5 * (depth + torch.flip(model(torch.flip(x, [3])), [3]))
    return depth


def colorize(depth, vmin, vmax, cmap):
    import matplotlib

    norm = np.clip((depth - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    return (matplotlib.colormaps[cmap](norm)[..., :3] * 255).astype(np.uint8)


def collect_inputs(items):
    files = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        elif p.is_file():
            files.append(p)
        else:
            sys.exit(f"Input not found: {p}")
    if not files:
        sys.exit("No input images found.")
    return files


def main():
    ap = argparse.ArgumentParser(description="RepViT-BTS monocular metric depth inference (NYU Depth V2, indoor, 0-10 m).")
    ap.add_argument("inputs", nargs="+", help="image file(s) and/or folder(s)")
    ap.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="weights file (downloaded automatically if the default is missing)")
    ap.add_argument("--output-dir", default="outputs", help="where results are written (default: outputs)")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N")
    ap.add_argument("--flip-tta", action="store_true", help="average with the horizontally flipped prediction (2 forward passes)")
    ap.add_argument("--max-depth", type=float, default=10.0,
                    help="upper bound in metres for clipping and for the colour scale (default 10). "
                         "The network itself always predicts in (0, 10) m")
    ap.add_argument("--input-size", type=parse_size, default=NYU_INPUT_HW, metavar="HxW",
                    help="network input size, multiples of 32 (default 480x640, NYU frame); 'native' keeps the image size")
    ap.add_argument("--cmap", default="viridis", help="matplotlib colormap for the preview (default viridis, as in the paper)")
    ap.add_argument("--color-range", choices=("auto", "fixed"), default="auto",
                    help="preview scale: 'auto' = 1st-99th percentile of each image (default), "
                         "'fixed' = 0..--max-depth for all images (the paper's figure uses 0-10 m)")
    ap.add_argument("--save-npy", action="store_true", help="also save float32 depth in metres as .npy")
    ap.add_argument("--no-verify", action="store_true", help="skip the SHA-256 check of the checkpoint")
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    checkpoint = resolve_checkpoint(args.checkpoint, verify=not args.no_verify)
    model, meta = load_model(checkpoint, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded {checkpoint.name} ({n_params / 1e6:.2f} M parameters) on {device}"
          + (f" | {meta.get('name')}" if meta.get("name") else ""))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in collect_inputs(args.inputs):
        with Image.open(path) as src:
            img = ImageOps.exif_transpose(src).convert("RGB")
        x = preprocess(img, args.input_size).to(device)
        t0 = time.perf_counter()
        depth = predict(model, x, args.flip_tta)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000
        if depth.shape[-2:] != (img.height, img.width):  # back to the input image resolution
            depth = F.interpolate(depth, size=(img.height, img.width), mode="bilinear", align_corners=False)
        d = depth[0, 0].float().cpu().numpy()
        d = np.clip(d, 1e-3, args.max_depth)

        stem = out_dir / path.stem
        if args.color_range == "auto":
            vmin, vmax = (float(v) for v in np.percentile(d, (1, 99)))
        else:
            vmin, vmax = 0.0, args.max_depth
        Image.fromarray(colorize(d, vmin, vmax, args.cmap)).save(f"{stem}_depth_color.png")
        Image.fromarray(np.round(d * 1000.0).astype(np.uint16)).save(f"{stem}_depth_mm.png")  # 16-bit, millimetres
        if args.save_npy:
            np.save(f"{stem}_depth_m.npy", d.astype(np.float32))
        print(f"{path.name}: {img.width}x{img.height} -> net {x.shape[-1]}x{x.shape[-2]}, "
              f"depth min/median/max = {d.min():.3f}/{np.median(d):.3f}/{d.max():.3f} m, "
              f"{dt:.1f} ms{' (flip-TTA)' if args.flip_tta else ''}, colour scale {vmin:.2f}-{vmax:.2f} m "
              f"-> {stem}_depth_*.png")


if __name__ == "__main__":
    main()
