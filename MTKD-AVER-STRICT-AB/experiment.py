"""Strict A/B experiment derived from the completed, archived A/B manifest."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import sys
import baseline_utils as base

HERE = Path(__file__).resolve().parent
OLD = base.ROOT / 'checkpoints/aver_lr_ab_seed0'
OUT = base.ROOT / 'checkpoints/aver_lr_strict_ab_seed0'
base.OUT = OUT


def verify_tools(plan):
    for name, expected in plan['tool_hashes'].items():
        if base.digest(HERE / name) != expected:
            raise RuntimeError('实验工具发生变化: ' + name)


def prepare():
    if (OUT / 'manifest.json').exists():
        plan = json.loads((OUT / 'manifest.json').read_text())
        verify_tools(plan)
        base.verify_files(plan)
        print('已有严格实验计划:', OUT)
        return
    if OUT.exists():
        raise RuntimeError('输出目录已存在但计划不完整，不覆盖: ' + str(OUT))
    plan = json.loads((OLD / 'manifest.json').read_text())
    base.OUT = OLD
    try:
        base.verify_files(plan)
    finally:
        base.OUT = OUT
    if plan['configs']['A_code']['milestones'] != [150, 180, 210] or plan['configs']['B_appendix']['milestones'] != [100, 150]:
        raise RuntimeError('旧 A/B 日程与预期不符')
    changed = {k for k in plan['configs']['A_code'] if plan['configs']['A_code'][k] != plan['configs']['B_appendix'][k]}
    if changed != {'milestones', 'checkpoint_dir', 'trial'}:
        raise RuntimeError('旧 A/B 配置存在额外差异')
    commands, configs = {}, {}
    for name, _ in base.ARMS:
        old = plan['commands'][name]
        if old[1:3] != ['-u', 'train_student_avg.py']:
            raise RuntimeError('未知的原命令格式')
        options = list(old[3:])
        cfg = dict(plan['configs'][name])
        cfg.update(checkpoint_dir=str(OUT / name), trial='strict_' + name + '_seed0')
        for flag, key in [('--checkpoint-dir', 'checkpoint_dir'), ('--trial', 'trial')]:
            options[options.index(flag) + 1] = cfg[key]
        commands[name] = [sys.executable, '-u', str(HERE / 'strict_train.py'),
                          '--source', str(OUT / 'source'), '--output', str(OUT), '--arm', name, '--'] + options
        configs[name] = cfg
    OUT.mkdir(parents=True)
    shutil.copytree(OLD / 'source', OUT / 'source', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    plan.update(created=datetime.datetime.now().isoformat(), parent_manifest=str(OLD / 'manifest.json'),
                parent_manifest_sha256=base.digest(OLD / 'manifest.json'), commands=commands, configs=configs,
                strict={'deterministic_algorithms': True, 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'},
                tool_hashes={name: base.digest(HERE / name) for name in ['experiment.py', 'baseline_utils.py', 'strict_train.py', 'run.sh']})
    base.save_json(OUT / 'manifest.json', plan)
    base.verify_files(plan)
    print('计划已保存:', OUT)
    print('严格 A/B：各 240 轮；B 组前 100 轮逐轮核对记录，不一致即停止。')


def run():
    plan = json.loads((OUT / 'manifest.json').read_text())
    verify_tools(plan)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    base.run()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'run', 'status', 'results'])
    args = parser.parse_args()
    try:
        if args.mode in ('prepare', 'run'):
            globals()[args.mode]()
        else:
            getattr(base, args.mode)()
    except Exception as exc:
        print('ERROR:', exc, file=sys.stderr)
        sys.exit(1)
