#!/usr/bin/env bash
# Published checkpoints -> checkpoints/. Usage: scripts/download_checkpoints.sh gr00t|gr00t_30p|gr00t_10p|pi05|reki|xr1 ...
# pi05 also needs the tokenizer of google/paligemma-3b-pt-224, which is gated: accept its terms on the
# Hugging Face Hub and log in with `hf auth login` first.
set -euo pipefail
source "$(dirname "$0")/common.sh"
hub() {  # hub <repository> <directory below checkpoints/> [file patterns...]
  uv run -q --no-project --with huggingface_hub python - "$@" << 'PY'
import sys
from huggingface_hub import snapshot_download
repo, directory, *patterns = sys.argv[1:]
snapshot_download(repo, local_dir=f"checkpoints/{directory}", allow_patterns=patterns or None)
PY
}
gr00t() {  # weights and normalization only; the training state is much larger
  hub robocasa/robocasa365_checkpoints robocasa365 "$1/*.json" "$1/*.safetensors" "$1/experiment_cfg/*"
}
[ $# -gt 0 ] || { sed -n 2,4p "$0"; exit 1; }
for name in "$@"; do
  case $name in
    gr00t) gr00t gr00t_n1-5/foundation_model_learning/target_posttraining/composite_seen/checkpoint-60000 ;;
    gr00t_30p | gr00t_10p) gr00t "gr00t_n1-5/target_fraction/composite_seen_${name#gr00t_}" ;;
    pi05) hub lerobot/pi05_robocasa pi05_robocasa
          hub google/paligemma-3b-pt-224 paligemma-tokenizer "tokenizer*" special_tokens_map.json added_tokens.json config.json ;;
    reki) hub kyutai/reki-2b-robocasa365 reki-2b-robocasa365 ;;
    xr1) hub XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365 xr1-robocasa365 ;;
    *) echo "unknown checkpoint $name"; exit 1 ;;
  esac
done
