#!/usr/bin/env bash
# Xiaomi-Robotics-1 policy server: .venvs/xr1 (Python 3.12, transformers 4.57.1, torch 2.8.0).
set -euo pipefail
source "$(dirname "$0")/common.sh"
FLASH_ATTN=https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
venv xr1 3.12
$PIP torch==2.8.0 torchvision==0.23.0 --index-url "$TORCH_INDEX"
$PIP transformers==4.57.1 pillow pyzmq huggingface_hub "$FLASH_ATTN"
$PIP --no-deps -e .
"$PY" -c "import flash_attn, stallrec, torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
