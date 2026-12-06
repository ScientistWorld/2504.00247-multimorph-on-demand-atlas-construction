#!/usr/bin/env python3
"""Per-group optimisation of stationary velocity fields (brute force / private search).

--init zero        : classic iterative atlas construction from scratch (the
                     optimisation the paper's feed-forward model exists to avoid).
--init multimorph  : start from the released model's centred velocities and keep
                     optimising the group objective on the test images.

Objective (paper's unsupervised terms): local NCC of each warped image to the
group-mean template + lam * ||grad u||^2. Velocities live on the half-resolution
grid, are re-centred (zero group mean) every step and integrated by scaling and
squaring, exactly like the model's output head.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("NEURITE_BACKEND", "pytorch")
os.environ.setdefault("VXM_BACKEND", "pytorch")

import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE / "method" / "multimorph_upstream" / "src"))
sys.path.insert(0, str(WORKSPACE / "method"))

import layers  # noqa: E402
from build_atlas_inference import load_model  # noqa: E402
from finetune_multimorph import grad_l2, local_ncc  # noqa: E402
from run_multimorph import DEFAULT_MODEL, integrate, load_group  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--init", choices=["zero", "multimorph"], default="zero")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--lam", type=float, default=1.0)
    args = parser.parse_args()

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image, spec = load_group(args.group_dir)  # (m, 1, H, W, D)
    size = list(image.shape[-3:])
    m = image.shape[0]
    model = load_model(str(DEFAULT_MODEL), size).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    x = image.unsqueeze(0).to(device)
    if args.init == "multimorph":
        with torch.no_grad():
            model(x)
            init = model.velocity_field.detach().clone()
    else:
        init = torch.zeros((1, m, 3, *[s // 2 for s in size]), device=device)
    velocity = init.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([velocity], lr=args.lr)
    warp = layers.group.Warp3d(size).to(device)
    for step in range(args.steps):
        centred = velocity - velocity.mean(dim=1, keepdim=True)
        disp = integrate(model, centred)
        warped = warp(x, disp)
        template = warped.mean(dim=1, keepdim=True).expand_as(warped)
        loss = local_ncc(template.reshape(m, 1, *size), warped.reshape(m, 1, *size)) + args.lam * grad_l2(disp)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step + 1) % 50 == 0:
            print(f"step {step + 1} loss {float(loss):.5f}", flush=True)
    with torch.no_grad():
        disp = integrate(model, velocity - velocity.mean(dim=1, keepdim=True))[0]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "displacement.npy", disp.float().cpu().numpy())
    (args.output_dir / "metadata.json").write_text(json.dumps(
        {"method": f"iterative_svf_{args.init}", "steps": args.steps, "lr": args.lr, "lam": args.lam}) + "\n")


if __name__ == "__main__":
    main()
