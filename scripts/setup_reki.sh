#!/usr/bin/env bash
# REKI-2B policy server: .venvs/reki (Python 3.12, reki-vla 0.1.0, torch 2.10.0).
set -euo pipefail
source "$(dirname "$0")/common.sh"
venv reki 3.12
$PIP torch==2.10.0 torchvision==0.25.0 --index-url "$TORCH_INDEX"
$PIP reki-vla==0.1.0 pyzmq huggingface_hub
$PIP --no-deps -e .
"$PY" -c "import reki, stallrec, torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
