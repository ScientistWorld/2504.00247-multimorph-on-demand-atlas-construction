#!/usr/bin/env python3
"""Probe: MultiMorph without group-specific feature sharing.

Same released checkpoint, same forward pass, same centrality layer and
integration. The only change: every GroupBlock summary (the mean over the
group of each layer's features) is computed over a fixed external group of
K fit subjects instead of over the input group. Each input subject therefore
sees in-distribution summary features but no information about the other
members of its group. The velocities of the input subjects are then centred
over the input group (the centrality layer) and integrated as in the
reference.
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
os.environ.setdefault("NEURITE_BACKEND", "pytorch")
os.environ.setdefault("VXM_BACKEND", "pytorch")
import numpy as np, torch, einops
import torch.nn.functional as F

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "method"))
sys.path.insert(0, str(WS))
import run_multimorph as R  # also puts the upstream src on sys.path
from data import oasis1_gym as O
import layers
from layers import group as G

STATE = {"m": None}

def _summary(t):
    m = STATE["m"]
    return torch.mean(t[:, m:], dim=1, keepdim=False)

def fast_forward(self, x):
    n = x.shape[1]
    weight_x = self.weights[:, :self.in_channels]
    weight_mean = self.weights[:, self.in_channels:]
    meanx = _summary(x)
    x = einops.rearrange(x, 'b n c h w d -> (b n) c h w d')
    ox = F.conv3d(x, weight=weight_x, bias=self.bias, stride=self.stride, padding=self.padding,
                  dilation=self.dilation, groups=self.groups)
    om = F.conv3d(meanx, weight_mean, bias=None, stride=self.stride, padding=self.padding,
                  dilation=self.dilation, groups=self.groups)
    out = ox + om
    if self.do_instancenorm:
        out = self.instance_norm(out)
    if self.do_activation:
        out = self.activation(out)
    return einops.rearrange(out, '(b n) c h w d -> b n c h w d', n=n)

_orig_up = G.FastMeanConv3dUp.forward
def up_forward(self, x, y):
    # Run the original code with the group mean replaced by the external mean:
    # temporarily swap torch.mean for the summary over the external entries.
    real_mean = torch.mean
    def fake_mean(t, dim=None, keepdim=False, **kw):
        if dim == 1 and keepdim is False and t.dim() == 6:
            return real_mean(t[:, STATE["m"]:], dim=1, keepdim=False)
        return real_mean(t, dim=dim, keepdim=keepdim, **kw) if dim is not None else real_mean(t, **kw)
    torch.mean = fake_mean
    try:
        return _orig_up(self, x, y)
    finally:
        torch.mean = real_mean

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    image, spec = R.load_group(a.group_dir)            # (m, 1, H, W, D)
    m = image.shape[0]
    fit = O.fit_subjects()
    ext_ids = fit[::max(1, len(fit) // a.k)][:a.k]
    ext = [O.quantize_image(O.load_subject(s)[0]).astype(np.float32) / 255.0 for s in ext_ids]
    ext = torch.from_numpy(np.stack(ext))[:, None]      # (K, 1, H, W, D)
    assert ext.shape[1:] == image.shape[1:], (ext.shape, image.shape)
    x = torch.cat([image, ext], 0)
    STATE["m"] = m
    G.FastMeanConv3d.forward = fast_forward
    G.FastMeanConv3dUp.forward = up_forward
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = R.load_model(str(R.DEFAULT_MODEL.resolve()), list(x.shape[-3:]))
    model.subtract_mean = False
    model = model.to(dev).eval()
    with torch.no_grad():
        model(x.unsqueeze(0).to(dev))
        v = model.velocity_field[:, :m]
        v = v - v.mean(dim=1, keepdim=True)              # centrality over the input group
        disp = R.integrate(model, v)[0].float().cpu()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(a.output_dir / "displacement.npy", disp.numpy().astype(np.float32))
    (a.output_dir / "metadata.json").write_text(json.dumps({"method": "probe_ext_summary", "n_images": m,
        "external": ext_ids, "device": str(dev)}) + "\n")

if __name__ == "__main__":
    main()
