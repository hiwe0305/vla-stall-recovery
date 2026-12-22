# Sourced by the other scripts: paths and small helpers.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
unset PYTHONPATH                      # e.g. a ROS installation on it breaks the imports
export HF_HUB_DISABLE_XET=1
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}
command -v uv > /dev/null || { echo "install uv first: https://docs.astral.sh/uv/"; exit 1; }

clone() {  # clone <url> <dir> <commit or tag>
  [ -d "$2" ] || git clone -q "$1" "$2"
  git -C "$2" checkout -q "$3" 2> /dev/null || { git -C "$2" fetch -q --tags origin "$3"; git -C "$2" checkout -q "$3"; }
}
venv() {  # venv <name> <python version>: creates .venvs/<name>, sets PY and PIP
  [ -d ".venvs/$1" ] || uv venv -q --python "$2" ".venvs/$1"
  PY=$ROOT/.venvs/$1/bin/python
  PIP="uv pip install -q --python $PY"
}
