#!/usr/bin/env python3
"""MultiMorph inference variants for the red-team audit.

All variants run the released MultiMorph network (same checkpoint and the same
upstream data loader as method/run_multimorph.py) and write the gym's output
contract (artifacts.npz + metadata.json).

Modes
-----
plain   : one forward pass (optionally --no-centrality, --input-downsample 2,
          --passes N for a cascade that re-applies the network to the warped
          group and composes the displacements).
refine  : forward pass, then test-time refinement of the per-subject
          displacements on the GPU with either an image loss (honest
          instance optimisation) or a label loss (uses the evaluation labels).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NEURITE_BACKEND", "pytorch")
os.environ.setdefault("VXM_BACKEND", "pytorch")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

WS = Path("/home/user")
sys.path.insert(0, str(WS / "method" / "multimorph_upstream" / "src"))

from build_atlas_inference import load_model  # noqa: E402
from dataloader import PadtoDivisible, SubGroupLoader3D  # noqa: E402
import layers  # noqa: E402

RELEASE = WS / "data/downloads/oasis3d_demo"
CSV = RELEASE / "data/oasis_3d_data/metadata.csv"
MODEL = RELEASE / "models/model_cvpr.pt"


def load_group(rows: list[int]):
    data = pd.read_csv(CSV)
    data = data.iloc[rows].reset_index(drop=True)
    imgs = [str((RELEASE / p).resolve()) for p in data["img_path"]]
    segs = [str((RELEASE / p).resolve()) for p in data["segmentation_path"]]
    ds = SubGroupLoader3D(data=imgs, labels=None, segmentations=segs, file_names=imgs,
                          segmentation_to_one_hot=False, transform=PadtoDivisible())
    sample = ds[0]
    image = sample["image"].unsqueeze(0)  # (1,G,1,H,W,D)
    seg = sample["segmentation"].unsqueeze(0)  # (1,G,1,H,W,D)
    return image, seg


def build_model(img_size, no_centrality: bool):
    model = load_model(str(MODEL), list(img_size))
    model.eval()
    if no_centrality:
        model.subtract_mean = False
    return model


def forward(model, image: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model(image)


def upsample_field(field: torch.Tensor, size) -> torch.Tensor:
    """(N,3,h,w,d) voxel displacement -> (N,3,H,W,D) voxel displacement."""
    h, w, d = field.shape[-3:]
    H, W, D = size
    up = F.interpolate(field, size=tuple(size), mode="trilinear", align_corners=True)
    scale = torch.tensor([(H - 1) / (h - 1), (W - 1) / (w - 1), (D - 1) / (d - 1)],
                         dtype=up.dtype, device=up.device).view(1, 3, 1, 1, 1)
    return up * scale


def downsample_field(field: torch.Tensor, size) -> torch.Tensor:
    H, W, D = field.shape[-3:]
    h, w, d = size
    dn = F.interpolate(field, size=tuple(size), mode="trilinear", align_corners=True)
    scale = torch.tensor([(h - 1) / (H - 1), (w - 1) / (W - 1), (d - 1) / (D - 1)],
                         dtype=dn.dtype, device=dn.device).view(1, 3, 1, 1, 1)
    return dn * scale


def predict(image: torch.Tensor, args) -> torch.Tensor:
    """Return (1,G,3,H,W,D) displacement on CPU."""
    size = image.shape[-3:]
    if args.input_downsample > 1:
        g = image.shape[1]
        small = F.interpolate(image[0], scale_factor=1.0 / args.input_downsample,
                              mode="trilinear", align_corners=False)  # (G,1,h,w,d)
        model = build_model(small.shape[-3:], args.no_centrality)
        disp_small = forward(model, small.unsqueeze(0))[0]  # (G,3,h,w,d)
        disp = upsample_field(disp_small, size).unsqueeze(0)
        assert disp.shape[1] == g
        return disp

    model = build_model(size, args.no_centrality)
    disp = forward(model, image)
    warp = layers.group.Warp3d(list(size))
    for _ in range(1, args.passes):
        with torch.no_grad():
            moved = warp(image, disp)
            disp2 = forward(model, moved)
            # x -> x + u2(x) + u1(x + u2(x))
            disp = disp2 + warp(disp, disp2)
    return disp


def smoothness(field: torch.Tensor) -> torch.Tensor:
    return sum(torch.mean(torch.diff(field, dim=a) ** 2) for a in (2, 3, 4)) / 3.0


def local_ncc(i: torch.Tensor, j: torch.Tensor, win: int = 5) -> torch.Tensor:
    """Mean squared local normalised cross-correlation (VoxelMorph form), (N,1,h,w,d)."""
    filt = torch.ones(1, 1, win, win, win, device=i.device, dtype=i.dtype)
    pad = win // 2
    n = float(win ** 3)
    s = lambda x: F.conv3d(x, filt, padding=pad)  # noqa: E731
    i_sum, j_sum = s(i), s(j)
    i2_sum, j2_sum, ij_sum = s(i * i), s(j * j), s(i * j)
    u_i, u_j = i_sum / n, j_sum / n
    cross = ij_sum - u_j * i_sum - u_i * j_sum + u_i * u_j * n
    i_var = i2_sum - 2 * u_i * i_sum + u_i * u_i * n
    j_var = j2_sum - 2 * u_j * j_sum + u_j * u_j * n
    return torch.mean(cross * cross / (i_var * j_var + 1e-5))


def refine(image: torch.Tensor, seg: torch.Tensor, disp0: torch.Tensor, args) -> torch.Tensor:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    size = list(image.shape[-3:])
    half = [s // 2 for s in size]
    u0 = downsample_field(disp0[0].to(device), half)  # (G,3,h,w,d)
    if args.loss in ("image", "ncc"):
        src = F.avg_pool3d(image[0].to(device), 2)  # (G,1,h,w,d)
    else:
        seg_full = seg[0, :, 0].to(device)
        labels = [int(v) for v in torch.unique(seg_full).tolist() if int(v) != 0]
        onehot = torch.stack([(seg_full == lab).float() for lab in labels], dim=1)  # (G,L,H,W,D)
        src = F.avg_pool3d(onehot, 2)
        del onehot, seg_full
    st = layers.SpatialTransformer(half)
    st.grid = st.grid.to(device)
    if args.param == "svf":
        return refine_svf(src, u0, disp0, size, half, st, device, args)
    # Residual displacement lives on a coarse (1/4 resolution) control grid and
    # is upsampled, so the refinement stays smooth; it is re-centred over the
    # group at every step so the atlas stays central.
    coarse = [s // 4 for s in size]
    delta = torch.zeros((u0.shape[0], 3, *coarse), device=device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=args.lr)
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        dc = upsample_field(delta - delta.mean(dim=0, keepdim=True), half)
        u = u0 + dc
        warped = st(src, u)
        atlas = warped.mean(dim=0, keepdim=True)
        if args.loss == "image":
            sim = torch.mean((warped - atlas) ** 2) * 100.0
        elif args.loss == "ncc":
            # the paper's training objective: NCC of each warped subject to the group mean
            sim = -local_ncc(warped, atlas.expand_as(warped))
        else:
            inter = (warped * atlas).sum(dim=(2, 3, 4))
            denom = warped.sum(dim=(2, 3, 4)) + atlas.sum(dim=(2, 3, 4))
            sim = 1.0 - ((2.0 * inter + 1e-5) / (denom + 1e-5)).mean()
        loss = sim + args.smooth * smoothness(u)
        loss.backward()
        opt.step()
        if step % 25 == 0 or step == args.steps - 1:
            print(f"refine step {step} loss {float(loss):.5f} sim {float(sim):.5f}", flush=True)
    dc = (delta - delta.mean(dim=0, keepdim=True)).detach()
    up = upsample_field(dc, size).cpu()
    del src, st
    return disp0 + up.unsqueeze(0)


def gauss_smooth(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return x
    k = int(2 * round(2 * sigma) + 1)
    t = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
    g = torch.exp(-(t ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    c = x.shape[1]
    for dim in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + dim] = k
        w = g.view(shape).repeat(c, 1, 1, 1, 1)
        pad = tuple(k // 2 if d == dim else 0 for d in range(3))
        x = F.conv3d(x, w, padding=pad, groups=c)
    return x


def sim_loss(warped: torch.Tensor, loss: str) -> torch.Tensor:
    atlas = warped.mean(dim=0, keepdim=True)
    if loss == "image":
        return torch.mean((warped - atlas) ** 2) * 100.0
    if loss == "ncc":
        return -local_ncc(warped, atlas.expand_as(warped))
    inter = (warped * atlas).sum(dim=(2, 3, 4))
    denom = warped.sum(dim=(2, 3, 4)) + atlas.sum(dim=(2, 3, 4))
    return 1.0 - ((2.0 * inter + 1e-5) / (denom + 1e-5)).mean()


def refine_svf(src, u0, disp0, size, half, st, device, args) -> torch.Tensor:
    """Diffeomorphic refinement: a Gaussian-smoothed, group-centred stationary
    velocity field is integrated by scaling and squaring (as in the network's
    own output layer) and composed with the network's displacement:
        x -> x + r(x) + u0(x + r(x))."""
    vint = layers.VecInt(half, nsteps=7)
    v = torch.zeros_like(u0, requires_grad=True)
    opt = torch.optim.Adam([v], lr=args.lr)

    def field(vel):
        vc = gauss_smooth(vel - vel.mean(dim=0, keepdim=True), args.sigma)
        return vint(vc)

    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        r = field(v)
        u = r + st(u0, r)
        sim = sim_loss(st(src, u), args.loss)
        loss = sim + args.smooth * smoothness(r)
        loss.backward()
        opt.step()
        if step % 25 == 0 or step == args.steps - 1:
            print(f"svf refine step {step} loss {float(loss):.5f} sim {float(sim):.5f} "
                  f"|r|max {float(r.abs().max()):.2f}", flush=True)
    with torch.no_grad():
        r = field(v)
    r_full = upsample_field(r, size).cpu()  # (G,3,H,W,D)
    st_full = layers.SpatialTransformer(size)
    with torch.no_grad():
        total = r_full + st_full(disp0[0], r_full)
    return total.unsqueeze(0)


def save(out: Path, image, seg, disp, meta: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    size = list(image.shape[-3:])
    warp_lin = layers.group.Warp3d(size)
    warp_nn = layers.group.Warp3d(size, mode="nearest")
    with torch.no_grad():
        warped_images = warp_lin(image, disp)
        atlas = warped_images.mean(dim=1, keepdim=True)
        warped_seg = warp_nn(seg, disp)
        atlas_seg = torch.mode(warped_seg, dim=1, keepdim=True)[0]
    np.savez_compressed(
        out / "artifacts.npz",
        atlas=atlas.squeeze(0).numpy().astype(np.float32),
        displacement=disp.squeeze(0).numpy().astype(np.float32),
        velocity=np.empty((0,), dtype=np.float32),
        warped_segmentations=warped_seg.squeeze(0).numpy().astype(np.float32),
        atlas_segmentation=atlas_seg.squeeze(0).numpy().astype(np.float32),
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=str, required=True, help="comma-separated CSV row indices, e.g. 0,1,2,3")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--method", type=str, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", choices=["plain", "refine"], default="plain")
    p.add_argument("--no-centrality", action="store_true")
    p.add_argument("--input-downsample", type=int, default=1)
    p.add_argument("--passes", type=int, default=1)
    p.add_argument("--loss", choices=["image", "ncc", "label"], default="image")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--smooth", type=float, default=0.5)
    p.add_argument("--report-steps", type=int, default=1)
    p.add_argument("--param", choices=["coarse", "svf"], default="coarse")
    p.add_argument("--sigma", type=float, default=1.5)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rows = [int(r) for r in args.rows.split(",")]
    image, seg = load_group(rows)
    t0 = time.perf_counter()
    disp = predict(image, args)
    steps = 0
    if args.mode == "refine":
        disp = refine(image, seg, disp, args)
        steps = args.steps
    elapsed = time.perf_counter() - t0
    meta = {
        "method": args.method,
        "rows": rows,
        "n_images": len(rows),
        "image_shape": list(map(int, image.shape[-3:])),
        "transform_count": len(rows),
        "elapsed_seconds": elapsed,
        "seed": args.seed,
        "variant": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    if args.mode == "refine" and args.report_steps:
        meta["optimization_steps"] = steps
    save(args.out, image, seg, disp, meta)


if __name__ == "__main__":
    main()
