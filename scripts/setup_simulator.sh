#!/usr/bin/env bash
# The simulator and the GR00T policy: .venvs/sim (Python 3.10).
# RoboCasa365 1.0.1, robosuite 1.5.2, MuJoCo 3.3.1, GR00T N1.5, torch 2.7.1.
# ASSETS=0 skips the download of the kitchen assets (about 10 GB).
set -euo pipefail
source "$(dirname "$0")/common.sh"

ROBOCASA=921c9a5736a8d0ea5589657898aadcfa55a6a195
GROOT=9d7d7a9eb7ad30bd8ce30448d9ab53a918b45b10
ROBOCASA_SHIFT=f6cf988bb5a80aac7c0ba7b24cff32fb793d3ec1   # stage tracker and scene fingerprint
ROBOSUITE=5ce6643f3092639d08f7b0f90ed1c6a84f50552c        # RoboCasa needs more than the 1.5.2 wheel
FLASH_ATTN=https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/flash_attn-2.8.3.post2+cu12torch2.7cxx11abiTRUE-cp310-cp310-linux_x86_64.whl

mkdir -p third_party
clone https://github.com/robocasa/robocasa.git third_party/robocasa $ROBOCASA
clone https://github.com/robocasa-benchmark/Isaac-GR00T.git third_party/Isaac-GR00T $GROOT
clone https://github.com/HaochengWang23/RoboCasa-Shift.git third_party/RoboCasa-Shift $ROBOCASA_SHIFT
clone https://github.com/ARISE-Initiative/robosuite.git third_party/robosuite $ROBOSUITE

venv sim 3.10
# These pins contradict the packages' own metadata: RoboCasa asks for numpy 2.2.5, GR00T needs 1.26.4.
OVERRIDE=$(mktemp)
trap 'rm -f "$OVERRIDE"' EXIT
printf '%s\n' numpy==1.26.4 mujoco==3.3.1 opencv-python-headless==4.11.0.86 > "$OVERRIDE"
$PIP torch==2.7.1 torchvision==0.22.1
$PIP "$FLASH_ATTN"
$PIP --override "$OVERRIDE" \
  albumentations==1.4.18 av==12.3.0 dm_tree==0.1.8 einops==0.8.1 gymnasium==1.0.0 h5py \
  hydra-core==1.3.2 imageio kornia==0.7.4 matplotlib==3.10.0 numpydantic==1.6.7 omegaconf==2.3.0 \
  pandas==2.2.3 pydantic==2.10.6 PyYAML==6.0.2 timm==1.0.14 tqdm transformers==4.51.3 \
  typing_extensions==4.12.2 pyarrow accelerate protobuf==3.20.3 tyro peft==0.17.0 pyzmq \
  diffusers==0.30.2 "qpsolvers[quadprog]>=4.3.1" pynput pytest numba==0.61.2 scipy==1.15.3 Pillow \
  lxml termcolor numpy==1.26.4 mujoco==3.3.1 opencv-python-headless==4.11.0.86 PyOpenGL tomli huggingface_hub
$PIP --no-deps -e third_party/robosuite -e third_party/Isaac-GR00T -e third_party/robocasa \
  -e third_party/RoboCasa-Shift -e .

# RoboCasa refuses to import with a numpy other than 2.2.5: accept 1.26.4 too
RC=third_party/robocasa/robocasa
grep -q '"1.26.4"' $RC/__init__.py || sed -i 's/assert numpy.__version__ in \[/assert numpy.__version__ in ["1.26.4",/' $RC/__init__.py
for d in $RC third_party/robosuite/robosuite; do
  [ -f $d/macros_private.py ] || cp $d/macros.py $d/macros_private.py
done
if [ "${ASSETS:-1}" = 1 ] && [ ! -d $RC/models/assets/objects/objaverse ]; then
  echo y | "$PY" -m robocasa.scripts.download_kitchen_assets --type all
fi
MUJOCO_GL=egl "$PY" -c "
import flash_attn, gr00t, mujoco, numpy, robocasa, robosuite, stallrec, torch
from robocasa_shift.stage_tracking import get_task_stage_spec
print('mujoco', mujoco.__version__, 'robosuite', robosuite.__version__, 'numpy', numpy.__version__,
      'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
