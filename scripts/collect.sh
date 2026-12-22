#!/usr/bin/env bash
# Collect a run: one policy server and N simulator workers on one GPU. Finished items are skipped,
# so the script can be stopped and started again.
#   scripts/collect.sh <run> [originals] [rollouts] [timed]      (default: originals rollouts)
#   N=8       workers. On a 24 GB GPU we used 8 with GR00T, 5 with pi0.5, 6 with REKI-2B and XR-1
#   PORT=5555
#   VIDEO=1   also save videos (needed by stallrec.sim.render_check)
#   ARGS=...  further arguments of stallrec.sim.collect, e.g. ARGS=--allow-rounding
set -euo pipefail
source "$(dirname "$0")/common.sh"
[ $# -gt 0 ] || { sed -n 2,9p "$0"; exit 1; }
RUN=$1; shift
STUDIES=("$@"); [ $# -gt 0 ] || STUDIES=(originals rollouts)
N=${N:-8} PORT=${PORT:-5555}
SIM=.venvs/sim/bin/python
LOG=${STALLREC_OUTPUTS:-outputs}/logs/$RUN; mkdir -p "$LOG"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

POLICY=$($SIM -c "import sys; from stallrec.config import get_run; print(get_run(sys.argv[1]).policy)" "$RUN")
case $POLICY in gr00t) SERVER_PY=$SIM ;; *) SERVER_PY=.venvs/$POLICY/bin/python ;; esac
$SERVER_PY -m stallrec.policies.server --run "$RUN" --port "$PORT" > "$LOG/server_$PORT.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2> /dev/null || true' EXIT
until grep -q "ready on $PORT" "$LOG/server_$PORT.log"; do
  kill -0 $SERVER 2> /dev/null || { echo "the policy server stopped:"; tail -5 "$LOG/server_$PORT.log"; exit 1; }
  sleep 5
done

worker() {  # worker <study> <i>: restarted every few items, because robosuite leaks memory
  local code
  while :; do
    code=0
    # shellcheck disable=SC2086
    $SIM -m stallrec.sim.collect --run "$RUN" --study "$1" --worker "$2/$N" --max-items 8 \
      --policy "tcp://127.0.0.1:$PORT" ${VIDEO:+--video} ${ARGS:-} >> "$LOG/$1_$2.log" 2>&1 || code=$?
    [ $code -eq 3 ] || return $code
  done
}
for study in "${STUDIES[@]}"; do
  echo "$(date +%T) $RUN $study: $N workers, logs in $LOG"
  pids=()
  for i in $(seq 0 $((N - 1))); do (sleep $((i * 10)); worker "$study" "$i") & pids+=($!); done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  [ $failed -eq 0 ] || { echo "a worker of $study failed, see $LOG"; exit 1; }
done
echo "$(date +%T) done"
