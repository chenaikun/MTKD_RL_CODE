#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_bin="${PYTHON:-python}"
case "${1:-summary}" in
  start)
    if [[ -d "${MTKD_ROOT:-/root/autodl-tmp/mtkd}/checkpoints/aver_repro_check" ]]; then
      echo '诊断目录已存在，请先查看已有结果，不重复启动。' >&2
      exit 1
    fi
    screen -dmS avg-repro bash "$PWD/run.sh" _run
    echo '已提交短程诊断；输出保存在本目录 supervisor.log。'
    ;;
  _run) exec "$python_bin" -u probe.py run > supervisor.log 2>&1 ;;
  summary) exec "$python_bin" probe.py summary ;;
  *) echo 'Usage: bash run.sh start|summary' >&2; exit 2 ;;
esac
