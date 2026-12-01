#!/usr/bin/env bash
set -eo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/.."
python_bin="${PYTHON:-python}"
mtkd_root="${MTKD_ROOT:-/root/autodl-tmp/mtkd}"
mode="${1:-smoke}"
if (($#)); then shift; fi

case "$mode" in
  test)
    exec "$python_bin" tests/test_v2.py "$@"
    ;;
  resume|evaluate)
    if (($# < 1)); then
      echo "Usage: bash scripts/run_autodl.sh $mode /full/path/to/checkpoint.pth.tar" >&2
      exit 2
    fi
    checkpoint="$1"
    shift
    extra=()
    if [[ "$mode" == evaluate ]]; then extra+=(--evaluate); fi
    exec "$python_bin" -u train_student_rl.py --resume "$checkpoint" "${extra[@]}" "$@"
    ;;
  inspect)
    exec "$python_bin" scripts/inspect_run.py "$@"
    ;;
  smoke) stop=(--stop-after-epoch 2); timing=post; weights=policy ;;
  post_short) stop=(--stop-after-epoch 20); timing=post; weights=policy ;;
  pre_short) stop=(--stop-after-epoch 20); timing=pre; weights=policy ;;
  uniform_short) stop=(--stop-after-epoch 20); timing=post; weights=uniform ;;
  full) stop=(); timing=post; weights=policy ;;
  *)
    echo 'Modes: test smoke post_short pre_short uniform_short full resume evaluate inspect' >&2
    exit 2
    ;;
esac

exec "$python_bin" -u train_student_rl.py \
  --data "$mtkd_root/data" \
  --teacher-root "$mtkd_root/checkpoints/official_teachers/teachers/models" \
  --arch ShuffleV2 --dynamic \
  --teacher-name-list RegNetY_400MF RegNetX_400MF resnet32x4 wrn_28_4 \
  --batch-size 64 --workers 8 --epochs 240 --seed 0 \
  --init-lr 0.05 --milestones 150 180 210 \
  --agent-lr 0.1 --agent-step 1000 \
  --ce-weight 1 --kd-weight 1 --feat-weight 5 \
  --kd-T 4 --feat-kd mse \
  --reward-timing "$timing" --weight-mode "$weights" \
  --checkpoint-dir "$mtkd_root/checkpoints/student_rl_v2_$mode" \
  --trial "v2_${mode}_seed0" "${stop[@]}" "$@"
