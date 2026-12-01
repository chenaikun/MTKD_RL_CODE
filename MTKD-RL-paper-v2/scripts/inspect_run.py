"""Print saved best/last accuracy and whole-epoch policy statistics."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rl_runtime import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', help='checkpoint path, or a LAST_CHECKPOINT.txt pointer')
    args = parser.parse_args()
    path = Path(args.checkpoint)
    if path.name == 'LAST_CHECKPOINT.txt':
        path = Path(path.read_text().strip())
    state = load_checkpoint(path)
    print('实验目录:', path.parent)
    print('checkpoint:', path.name)
    print('已完成轮数:', state.get('next_epoch', state.get('epoch', -1) + 1))
    print('计划总轮数:', state.get('config', {}).get('epochs', '旧格式未记录'))
    print('当前 checkpoint Top-1:', state.get('acc'))
    best_path = path.parent / (state.get('arch', 'ShuffleV2') + '_best.pth.tar')
    if best_path.exists():
        best = load_checkpoint(best_path)
        print('Best Top-1:', best.get('acc'))
        print('Best 所在轮数:', best.get('epoch', -1) + 1)
    print('实验设置:', json.dumps({key: state.get('config', {}).get(key)
                                  for key in ('seed', 'reward_timing', 'weight_mode', 'dynamic')}, ensure_ascii=False))
    stats_path = path.parent / 'policy_stats.jsonl'
    if stats_path.exists():
        with stats_path.open() as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        if rows:
            # If a process died before checkpoint save, later stats can exist.
            completed_epoch = state.get('epoch', -1)
            saved_rows = [row for row in rows if row['epoch'] <= completed_epoch]
            if saved_rows:
                print('最近已保存轮次的策略统计:')
                print(json.dumps(saved_rows[-1], indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
