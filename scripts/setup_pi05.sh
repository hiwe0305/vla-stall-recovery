#!/usr/bin/env bash
# pi0.5 policy server: .venvs/pi05 (Python 3.12, LeRobot 0.6.0, torch 2.11.0).
set -euo pipefail
source "$(dirname "$0")/common.sh"
mkdir -p third_party
clone https://github.com/huggingface/lerobot.git third_party/lerobot v0.6.0
venv pi05 3.12
$PIP torch==2.11.0 torchvision==0.26.0 --index-url "$TORCH_INDEX"
$PIP -e "third_party/lerobot[pi]" pyzmq
$PIP --no-deps -e .
"$PY" -c "import lerobot, stallrec, torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
