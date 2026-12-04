#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_bin="${PYTHON:-python}"
case "${1:-status}" in
  test) exec "$python_bin" -m unittest -v test_strict ;;
  prepare) exec "$python_bin" experiment.py prepare ;;
  start)
    command -v screen >/dev/null
    "$python_bin" experiment.py prepare
    screen -dmS avg-strict-ab bash "$PWD/run.sh" _run
    echo '已提交后台任务，请用 bash run.sh status 确认。'
    ;;
  _run) exec "$python_bin" -u experiment.py run >> "${MTKD_ROOT:-/root/autodl-tmp/mtkd}/checkpoints/aver_lr_strict_ab_seed0/supervisor.log" 2>&1 ;;
  status|results) exec "$python_bin" experiment.py "$1" ;;
  *) echo 'Usage: bash run.sh test|prepare|start|status|results' >&2; exit 2 ;;
esac
