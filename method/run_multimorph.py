#!/usr/bin/env python3
"""Run the released MultiMorph 3D model on one gym group.

Usage (through the gym entry script scripts/atlas_methods/multimorph.sh):
    python method/run_multimorph.py --group-dir GROUP_DIR --output-dir OUT_DIR

Reads GROUP_DIR/group.json and its images, runs the authors' GroupNet3D
(GroupBlock mean feature sharing, centrality layer on the stationary velocity
fields, scaling-and-squaring integration) in one forward pass, and writes
OUT_DIR/displacement.npy (m, 3, H, W, D) plus the atlas image (mean of the
warped images) as OUT_DIR/atlas.nii.gz.

The ablation/variant switches exist for the gym's sanity checks only; the
reference configuration uses none of them.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("NEURITE_BACKEND", "pytorch")
os.environ.setdefault("VXM_BACKEND", "pytorch")

import einops
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

WORKSPACE = Path(__file__).resolve().parents[1]
UPSTREAM_SRC = WORKSPACE / "method" / "multimorph_upstream" / "src"
sys.path.insert(0, str(UPSTREAM_SRC))

from build_atlas_inference import load_model  # noqa: E402
from dataloader import PadtoDivisible, SubGroupLoader3D  # noqa: E402
import layers  # noqa: E402

DEFAULT_MODEL = WORKSPACE / "data/downloads/oasis3d_demo/models/model_cvpr.pt"


def load_group(group_dir: Path) -> tuple[torch.Tensor, dict]:
    spec = json.loads((group_dir / "group.json").read_text())
    paths = [str(group_dir / rel) for rel in spec["images"]]
    if len(paths) < 2:
        raise ValueError("atlas construction needs at least two images")
    dataset = SubGroupLoader3D(
        data=paths,
        labels=None,
        segmentations=None,
        file_names=paths,
        segmentation_to_one_hot=False,
        transform=PadtoDivisible(),
    )
    image = dataset[0]["image"]  # (m, 1, H, W, D), each image clipped to [0, 1]
    return image, spec


def integrate(model: torch.nn.Module, velocity: torch.Tensor) -> torch.Tensor:
    """Integrate (b, m, 3, h, w, d) velocities exactly as GroupNet3D.forward does."""
    disp = model.integrate_layer(velocity)
    if model.do_half_res:
        n = disp.shape[1]
        disp = einops.rearrange(disp, "b n c h w d -> (b n) c h w d")
        disp = model.resize_layer(disp)
        disp = einops.rearrange(disp, "(b n) c h w d -> b n c h w d", n=n)
    return disp


def predict(image: torch.Tensor, args: argparse.Namespace, device: torch.device) -> torch.Tensor:
    """Return displacement (m, 3, H, W, D) on the input grid."""
    full_size = list(image.shape[-3:])
    x = image
    if args.half_res_input:
        x = F.avg_pool3d(x, kernel_size=2, stride=2)
    size = list(x.shape[-3:])
    model = load_model(str(args.model_path.resolve()), size)
    if args.no_centrality:
        model.subtract_mean = False
    model = model.to(device).eval()
    x = x.unsqueeze(0).to(device)  # (1, m, 1, H, W, D)
    with torch.no_grad():
        disp = model(x)
        if args.flip_tta:
            velocity = model.velocity_field
            # mirror about a plane that maps the stride-2 half-res grid onto itself:
            # x_f[a] = x[158 - a], so half-res index i <-> 79 - i exactly
            model(torch.roll(torch.flip(x, dims=[3]), shifts=-1, dims=3))
            flipped = torch.flip(model.velocity_field, dims=[3]).clone()
            flipped[:, :, 0] = -flipped[:, :, 0]
            disp = integrate(model, 0.5 * (velocity + flipped))
    disp = disp[0]
    if args.half_res_input:
        scale = torch.tensor([(f - 1) / (s - 1) for f, s in zip(full_size, size)],
                             device=disp.device).view(1, 3, 1, 1, 1)
        disp = F.interpolate(disp, size=full_size, mode="trilinear", align_corners=True) * scale
    return disp.float().cpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-centrality", action="store_true", help="ablation: skip the centrality layer")
    parser.add_argument("--half-res-input", action="store_true", help="weaker variant: 2 mm input")
    parser.add_argument("--flip-tta", action="store_true", help="variant: average with left-right flipped pass")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False  # keep GPU and CPU inference numerically close
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available() or args.cpu:
        torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))

    image, spec = load_group(args.group_dir)
    if list(image.shape[-3:]) != list(spec["grid_shape"]):
        raise ValueError(f"padded image grid {list(image.shape[-3:])} != group grid {spec['grid_shape']}")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    try:
        disp = predict(image, args, device)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        device = torch.device("cpu")
        disp = predict(image, args, device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "displacement.npy", disp.numpy().astype(np.float32))

    warp = layers.group.Warp3d(list(image.shape[-3:]))
    with torch.no_grad():
        warped = warp(image.unsqueeze(0).to(device), disp.unsqueeze(0).to(device))
    atlas = warped.mean(dim=1)[0, 0].cpu().numpy()
    del warped
    affine = nib.load(str(args.group_dir / spec["images"][0])).affine
    nib.save(nib.Nifti1Image(atlas.astype(np.float32), affine), str(args.output_dir / "atlas.nii.gz"))
    (args.output_dir / "metadata.json").write_text(json.dumps({
        "method": "multimorph",
        "n_images": int(image.shape[0]),
        "model_path": str(args.model_path),
        "device": str(device),
        "variant": {k: bool(getattr(args, k)) for k in ("no_centrality", "half_res_input", "flip_tta")},
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
