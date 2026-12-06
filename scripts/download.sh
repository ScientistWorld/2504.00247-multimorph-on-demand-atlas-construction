#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container or
# submitting compute jobs. Idempotent: every fetch is skipped when its files
# already exist. Writes only workspace-local paths under data/downloads/.
#
# Estimated total download: ~6.9 GB streamed (6.6 GB neurite-oasis tar is
# streamed through tar and not stored), ~1.1 GB on disk after extraction.
#
# 1. data/downloads/oasis3d_demo/  (~0.1 GB)
#    Authors' public MultiMorph release: the CVPR checkpoint models/model_cvpr.pt
#    and four OASIS-1 demo volumes. Pinned commit.
# 2. data/downloads/neurite_oasis/ (~1.0 GB)
#    Public neurite-oasis v1.0 release (414 FreeSurfer-processed OASIS-1
#    subjects, https://github.com/adalca/medical-datasets/blob/master/neurite-oasis.md).
#    Only aligned_norm / aligned_seg35 of the `fit` and `dev` subjects listed in
#    data/oasis1_gym_subjects.json are extracted. The hidden test subjects are
#    NOT fetched here; they live only in eval/test/data/.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads

# ---------------------------------------------------------------- 1. checkpoint
if [ ! -e data/downloads/oasis3d_demo/models/model_cvpr.pt ] || \
   [ ! -e data/downloads/oasis3d_demo/data/oasis_3d_data/metadata.csv ]; then
  tmpdir="$(mktemp -d)"
  git clone --depth 1 --branch main https://github.com/mabulnaga/multimorph.git "$tmpdir/multimorph"
  git -C "$tmpdir/multimorph" checkout --detach 2de02657de4e3b13c83b0972ac99446408f0020f
  rm -rf data/downloads/multimorph_release
  mkdir -p data/downloads/multimorph_release/data
  cp -a "$tmpdir/multimorph/models" data/downloads/multimorph_release/models
  cp -a "$tmpdir/multimorph/data/oasis_3d_data" data/downloads/multimorph_release/data/oasis_3d_data
  ln -sfn multimorph_release data/downloads/oasis3d_demo
  rm -rf "$tmpdir"
fi

# ------------------------------------------------------- 2. neurite-oasis fit/dev
NEURITE_URL="https://huggingface.co/datasets/DalcaLab/neurite-oasis/resolve/main/neurite-oasis.v1.0.tar?download=true"
members="$(mktemp)"
python3 - "$members" <<'PY'
import json, sys
from pathlib import Path
subjects = json.loads(Path("data/oasis1_gym_subjects.json").read_text())
missing = []
for s in subjects["fit"] + subjects["dev"]:
    for f in ("aligned_norm.nii.gz", "aligned_seg35.nii.gz"):
        if not Path("data/downloads/neurite_oasis", s, f).is_file():
            missing.append(f"{s}/{f}")
if missing:
    missing += ["seg35_labels.txt", "subjects.txt"]
Path(sys.argv[1]).write_text("".join(m + "\n" for m in missing))
PY
if [ -s "$members" ]; then
  mkdir -p data/downloads/neurite_oasis
  echo "extracting $(wc -l < "$members") files from neurite-oasis v1.0 (streamed)"
  curl -L --fail --retry 3 "$NEURITE_URL" | tar -x -C data/downloads/neurite_oasis -T "$members"
fi
rm -f "$members"
