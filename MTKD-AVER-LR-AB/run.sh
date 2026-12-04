#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_bin="${PYTHON:-python}"
mode="${1:-status}"
case "$mode" in
  prepare) exec "$python_bin" experiment.py prepare ;;
  start)
    command -v screen >/dev/null
    "$python_bin" experiment.py prepare
    screen -dmS avg-lr-ab bash "$PWD/run.sh" _run
    echo '已提交后台任务。请执行 bash run.sh status 确认状态。'
    ;;
  _run) exec "$python_bin" -u experiment.py run >> "${MTKD_ROOT:-/root/autodl-tmp/mtkd}/checkpoints/aver_lr_ab_seed0/supervisor.log" 2>&1 ;;
  status|results) exec "$python_bin" experiment.py "$mode" ;;
  *) echo 'Usage: bash run.sh prepare|start|status|results' >&2; exit 2 ;;
esac
