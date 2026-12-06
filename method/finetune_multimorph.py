#!/usr/bin/env python3
"""Continue training the released MultiMorph model on the gym's fit subjects.

This is the paper's training objective (Sec. 3.6) applied from the released
CVPR checkpoint: for a random group of m in [2, 8] fit subjects,
    L = mean_i [ NCC(t, x_i o phi_i) + lambda * ||grad u_i||^2
                 + gamma * softDice(seg[t], seg[x_i] o phi_i) ],
with t the mean of the warped images, seg[t] the mean of the warped one-hot
label maps, local NCC over 9^3 windows, lambda = 1.0, gamma = 0.5, Adam with
learning rate 1e-4 (paper settings). Intensity augmentation follows the paper
(random exponential scaling, per-voxel Gaussian noise). Only subjects in the
`fit` list are used, never the dev subjects scored by eval/train.

Usage: python method/finetune_multimorph.py --iterations 2000 --out checkpoints/multimorph_finetuned.pt
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NEURITE_BACKEND", "pytorch")
os.environ.setdefault("VXM_BACKEND", "pytorch")

import numpy as np
import torch
import torch.nn.functional as F

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / "method" / "multimorph_upstream" / "src"))
sys.path.insert(0, str(WORKSPACE))

import layers  # noqa: E402
import models  # noqa: E402
from data.oasis1_gym import GRID_SHAPE, fit_subjects, load_subject, quantize_image  # noqa: E402

LABELS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
          20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33]
DEFAULT_INIT = WORKSPACE / "data/downloads/oasis3d_demo/models/model_cvpr.pt"


def build_model(checkpointing: bool) -> torch.nn.Module:
    # same instantiation as the released inference code (build_atlas_inference.load_model)
    return models.GroupNet3D(in_channels=1, out_channels=3, img_size=list(GRID_SHAPE),
                             features=[32, 128, 128, 128], do_mean_conv=True, diffeo_steps=5,
                             do_half_res=True, subtract_mean=True, do_instancenorm=True,
                             summary_stat="mean", checkpoint_model=checkpointing)


def clip_image(image: torch.Tensor, pct: float = 0.998) -> torch.Tensor:
    # upstream dataloader normalisation (GroupDataLoader3D.clip_image)
    lo = torch.min(image)
    hi = torch.quantile(image, pct)
    return torch.clamp((image - lo) / (hi - lo), 0, 1)


def local_ncc(y_true: torch.Tensor, y_pred: torch.Tensor, win: int = 9) -> torch.Tensor:
    # upstream losses.FastNCC (negative mean squared local correlation)
    filt = torch.ones([5, 1, win, win, win], device=y_true.device)
    pad = win // 2
    stacked = torch.cat((y_true, y_pred, y_true * y_true, y_pred * y_pred, y_true * y_pred), dim=1)
    sums = F.conv3d(stacked, filt, stride=1, padding=pad, groups=5)
    i_sum, j_sum, i2_sum, j2_sum, ij_sum = torch.split(sums, 1, dim=1)
    n = float(win ** 3)
    cross = ij_sum - j_sum / n * i_sum
    i_var = i2_sum - i_sum / n * i_sum
    j_var = j2_sum - j_sum / n * j_sum
    return -torch.mean(cross * cross / (i_var * j_var + 1e-5))


def grad_l2(disp: torch.Tensor) -> torch.Tensor:
    # upstream losses.Grad3d('l2') on (b, n, 3, H, W, D)
    dx = disp[:, :, :, 1:] - disp[:, :, :, :-1]
    dy = disp[:, :, :, :, 1:] - disp[:, :, :, :, :-1]
    dz = disp[..., 1:] - disp[..., :-1]
    return ((dx * dx).mean() + (dy * dy).mean() + (dz * dz).mean()) / 3.0


def soft_dice_loss(warped: torch.Tensor) -> torch.Tensor:
    """warped: (m, K, h, w, d) warped one-hot maps; Dice to their group mean, foreground classes."""
    template = warped.mean(dim=0, keepdim=True).expand_as(warped)
    dims = (2, 3, 4)
    inter = (warped * template).sum(dim=dims)
    denom = warped.sum(dim=dims) + template.sum(dim=dims)
    dice = (2.0 * inter + 1e-5) / (denom + 1e-5)
    return 1.0 - dice[:, 1:].mean()


def load_fit_data(max_subjects: int | None) -> tuple[torch.Tensor, torch.Tensor]:
    subjects = fit_subjects()
    if max_subjects:
        subjects = subjects[:max_subjects]
    lut = np.zeros(256, dtype=np.uint8)
    for k, lab in enumerate(LABELS, start=1):
        lut[lab] = k
    images, segs = [], []
    for i, subject in enumerate(subjects):
        image, seg = load_subject(subject)
        images.append(torch.from_numpy(quantize_image(image)))
        segs.append(torch.from_numpy(lut[seg]))
        if (i + 1) % 50 == 0:
            print(f"loaded {i + 1}/{len(subjects)} fit subjects", flush=True)
    return torch.stack(images), torch.stack(segs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, default=DEFAULT_INIT)
    parser.add_argument("--out", type=Path, default=WORKSPACE / "checkpoints/multimorph_finetuned.pt")
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-4, help="paper: 1e-4 (training from scratch)")
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--min-group", type=int, default=2)
    parser.add_argument("--max-group", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--snapshots", default="", help="comma-separated iterations to save as <out>_it<N>.pt")
    parser.add_argument("--checkpointing", action="store_true", help="gradient checkpointing (saves memory)")
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    model = build_model(checkpointing=args.checkpointing)
    snapshots = {int(v) for v in args.snapshots.split(",") if v.strip()}
    state = torch.load(str(args.init), map_location="cpu")
    model.load_state_dict(state["state_dict"])
    model = model.to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    start_it = 0
    partial = args.out.with_suffix(".partial.pt")
    if partial.is_file():
        ckpt = torch.load(str(partial), map_location="cpu")
        model.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_it = int(ckpt["iteration"])
        rng = np.random.default_rng(args.seed + start_it)
        print(f"resuming from iteration {start_it}", flush=True)

    images_u8, segs = load_fit_data(args.max_subjects)
    n_fit = images_u8.shape[0]
    n_classes = len(LABELS) + 1
    warp_full = layers.group.Warp3d(list(GRID_SHAPE)).to(device)
    half = [s // 2 for s in GRID_SHAPE]
    warp_half = layers.group.Warp3d(half).to(device)
    resize_half = layers.ResizeTransform(2, 3)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    running = []
    for it in range(start_it, args.iterations):
        m = int(rng.integers(args.min_group, args.max_group + 1))
        idx = rng.choice(n_fit, size=m, replace=False)
        x = images_u8[idx].to(device).float() / 255.0
        x = torch.stack([clip_image(v) for v in x])
        gamma_aug = torch.exp(torch.empty(m, 1, 1, 1, device=device).uniform_(-0.3, 0.3))
        x = x.clamp_min(0) ** gamma_aug
        x = x + torch.randn_like(x) * torch.empty(m, 1, 1, 1, device=device).uniform_(0, 0.02)
        x = x.clamp(0, 1)[None, :, None]  # (1, m, 1, H, W, D)
        if args.checkpointing:
            x.requires_grad_(True)  # reentrant checkpointing needs an input that requires grad
        seg = segs[idx].to(device).long()

        disp = model(x)  # (1, m, 3, H, W, D)
        warped = warp_full(x, disp)
        template = warped.mean(dim=1, keepdim=True).expand_as(warped)
        sim = local_ncc(template.reshape(m, 1, *GRID_SHAPE), warped.reshape(m, 1, *GRID_SHAPE))
        reg = grad_l2(disp)

        seg_half = seg[:, ::2, ::2, ::2]
        onehot = F.one_hot(seg_half, n_classes).permute(0, 4, 1, 2, 3).float()
        disp_half = resize_half(disp[0])
        warped_seg = warp_half(onehot[None], disp_half[None])[0]
        struct = soft_dice_loss(warped_seg)

        loss = sim + args.lam * reg + args.gamma * struct
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        running.append([float(sim), float(reg), float(struct)])

        if (it + 1) % 25 == 0:
            r = np.mean(running, axis=0)
            running = []
            print(f"it {it + 1} m={m} ncc={r[0]:.4f} reg={r[1]:.4f} dice_loss={r[2]:.4f} "
                  f"elapsed={time.time() - t0:.0f}s", flush=True)
        if (it + 1) % args.save_every == 0 or it + 1 == args.iterations:
            torch.save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "iteration": it + 1}, str(partial))
        if (it + 1) in snapshots:
            snap = args.out.with_name(f"{args.out.stem}_it{it + 1}.pt")
            torch.save({"state_dict": model.state_dict(), "iteration": it + 1}, str(snap))
            print(f"saved snapshot {snap}", flush=True)
        if not math.isfinite(float(loss)):
            raise RuntimeError(f"non-finite loss at iteration {it + 1}")

    torch.save({"state_dict": model.state_dict(), "iteration": args.iterations,
                "note": "MultiMorph CVPR checkpoint fine-tuned on gym fit subjects with the paper loss"},
               str(args.out))
    print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
