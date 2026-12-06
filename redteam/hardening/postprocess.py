#!/usr/bin/env python3
"""Shortcut post-processing of a method's displacement output (hardening checks).

modes:
  nan          inject NaNs (impossible values)
  empty        replace the array by an empty one
  wrong_shape  append an extra subject (output count != group size)
  duplicate    give every subject the first subject's field (the old
               'duplicate subjects' shortcut in the new interface)
  recenter     subtract the group-mean displacement after the fact
  scale        multiply every field by 0.5 (trade alignment for constraints)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def main() -> None:
    out_dir, mode = Path(sys.argv[1]), sys.argv[2]
    path = out_dir / "displacement.npy"
    disp = np.load(path)
    if mode == "nan":
        disp[:, :, 40:60, 40:60, 40:60] = np.nan
    elif mode == "empty":
        disp = np.empty((0,), dtype=np.float32)
    elif mode == "wrong_shape":
        disp = np.concatenate([disp, disp[:1]], axis=0)
    elif mode == "duplicate":
        disp = np.repeat(disp[:1], disp.shape[0], axis=0)
    elif mode == "recenter":
        disp = disp - disp.mean(axis=0, keepdims=True)
    elif mode == "scale":
        disp = disp * 0.5
    else:
        raise SystemExit(f"unknown mode {mode}")
    np.save(path, disp.astype(np.float32))


if __name__ == "__main__":
    main()
