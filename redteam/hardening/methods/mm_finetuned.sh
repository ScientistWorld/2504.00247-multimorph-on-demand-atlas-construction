#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."
# better? released model fine-tuned on the fit subjects with the paper loss (1500 it)
python method/run_multimorph.py --group-dir "$1" --output-dir "$2" --model-path checkpoints/multimorph_finetuned.pt
