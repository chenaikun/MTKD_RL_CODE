"""Run two AVER schedules using an untouched snapshot of the cloud baseline.

No training implementation is shipped or patched. Namespace logs are parsed
with AST literals, never eval. All commands use argv lists rather than a shell.
"""
import argparse
import ast
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('MTKD_ROOT', '/root/autodl-tmp/mtkd')).resolve()
SOURCE = Path(os.environ.get('AVER_SOURCE', str(ROOT / 'MTKD-RL'))).resolve()
OUT = ROOT / 'checkpoints' / 'aver_lr_ab_seed0'
TEACHERS = ['RegNetY_400MF', 'RegNetX_400MF', 'resnet32x4', 'wrn_28_4']
ARMS = [('A_code', [150, 180, 210]), ('B_appendix', [100, 150])]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def namespace(text):
    matches = re.findall(r'^Args:(Namespace\(.*\))\s*$', text, re.M)
    if len(matches) != 1:
        raise ValueError('历史日志必须包含唯一的 Args:Namespace(...)')
    cleaned = re.sub(r'<(?:Root)?Logger [^>]*>', 'None', matches[0])
    node = ast.parse(cleaned, mode='eval').body
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != 'Namespace' or node.args:
        raise ValueError('无法解析历史启动参数')
    result = {}
    for kw in node.keywords:
        if kw.arg is None or kw.arg in result:
            raise ValueError('非法或重复的历史参数')
        result[kw.arg] = ast.literal_eval(kw.value)
    return result


def parser_options(path):
    options = {}
    tree = ast.parse(Path(path).read_text())
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != 'add_argument' or not isinstance(node.func.value, ast.Name) or node.func.value.id != 'parser':
            continue
        flags = [ast.literal_eval(x) for x in node.args]
        flag = next((x for x in flags if x.startswith('--')), None)
        if not flag:
            raise ValueError('不支持的训练入口位置参数')
        kw = {x.arg: x.value for x in node.keywords}
        dest = ast.literal_eval(kw['dest']) if 'dest' in kw else flag[2:].replace('-', '_')
        action = ast.literal_eval(kw['action']) if 'action' in kw else 'store'
        if action not in ('store', 'store_true', 'store_false'):
            raise ValueError('不支持的参数类型: ' + dest)
        options[dest] = (flag, action)
    if not options:
        raise ValueError('没有找到原 AVER 的参数定义')
    return options


def argv_for(options, config):
    argv = []
    for dest, (flag, action) in options.items():
        if dest not in config:
            raise ValueError('历史日志缺少当前入口参数，不能默用新默认值: ' + dest)
        value = config[dest]
        if action != 'store':
            if value is (action == 'store_true'):
                argv.append(flag)
        elif value is not None:
            argv.append(flag)
            if isinstance(value, (list, tuple)):
                argv.extend(str(x) for x in value)
            else:
                argv.append(str(value))
    return argv


def training_metrics(text):
    # Each test header is followed by Top-1; the final best-model re-evaluation
    # repeats epoch 239 and is intentionally excluded from the training curve.
    train_text = text.split('Evaluate the best model:')[0]
    points = re.findall(r'Test epoch:(\d+)\s+Test_loss_cls:[^\n]*\nTest top-1 accuracy:\s*([\d.]+)', train_text)
    curve = [(int(e), float(a)) for e, a in points]
    epochs = [e for e, _ in curve]
    if epochs != list(range(len(epochs))):
        raise ValueError('日志测试轮次不连续或重复，不能自动汇总')
    best = max(curve, key=lambda x: x[1]) if curve else None
    return {'completed_epochs': curve[-1][0] + 1 if curve else 0,
            'last_top1': curve[-1][1] if curve else None,
            'best_top1': best[1] if best else None,
            'best_human_epoch': best[0] + 1 if best else None,
            'curve': curve}


def teacher_paths(path):
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'teacher_model_path_dict' for t in node.targets):
            table = ast.literal_eval(node.value)
            return {name: str((SOURCE / table[name]).resolve()) for name in TEACHERS}
    raise ValueError('setting.py 中未找到可直接读取的教师路径字典')


def prepare():
    if (OUT / 'manifest.json').exists():
        print('已有实验计划，将使用已保存的源码和参数:', OUT)
        return
    logs = sorted((ROOT / 'checkpoints/student_avg_full').glob('*/*.txt'))
    candidates = []
    for log in logs:
        text = log.read_text(errors='replace')
        if 'Args:Namespace(' in text:
            cfg = namespace(text)
            if cfg.get('arch') == 'ShuffleV2' and cfg.get('seed') == 0 and cfg.get('epochs') == 240:
                candidates.append((log, cfg, text))
    if len(candidates) != 1:
        raise ValueError('需要唯一的历史 AVER seed0/240 轮日志，找到 %d 个' % len(candidates))
    log, cfg, old_text = candidates[0]
    expected = {'teacher_name_list': TEACHERS, 'batch_size': 64, 'start_epoch': 0,
                'init_lr': 0.05, 'lr_type': 'multistep', 'milestones': [150, 180, 210],
                'feat_kd': 'mse', 'kd_T': 4, 'ce_weight': 1, 'kd_weight': 1,
                'feat_weight': 5, 'weight_decay': 0.0001, 'resume': '',
                'evaluate': False, 'pretrained': False, 'dummy': False,
                'multiprocessing_distributed': False, 'world_size': 1, 'rank': 0}
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError('历史参数与计划不符: %s=%r，预期 %r；请先核实' % (key, cfg.get(key), value))
    baseline = training_metrics(old_text)
    if baseline['completed_epochs'] != 240 or baseline['best_top1'] != 78.38:
        raise ValueError('历史日志不是已确认的 240 轮 / 78.38% AVER')
    options = parser_options(SOURCE / 'train_student_avg.py')
    argv_for(options, cfg)
    teachers = teacher_paths(SOURCE / 'setting.py')
    for name, path in teachers.items():
        if not Path(path).is_file():
            raise ValueError('教师文件缺失: ' + path)
        # Relative paths would change meaning after snapshotting; do not patch.
    raw_setting = (SOURCE / 'setting.py').read_text()
    tree = ast.parse(raw_setting)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'teacher_model_path_dict' for t in node.targets):
            raw_table = ast.literal_eval(node.value)
            if any(not Path(raw_table[name]).is_absolute() for name in TEACHERS):
                raise ValueError('教师路径是相对路径；为避免改变原代码，请先反馈此信息')
    data_root = Path(cfg['data'])
    if not data_root.is_absolute():
        raise ValueError('历史 data 不是绝对路径，请先核实')
    data_files = [data_root / 'cifar-100-python' / x for x in ('train', 'test', 'meta')]
    for path in data_files:
        if not path.is_file():
            raise ValueError('数据文件缺失: ' + str(path))
    if OUT.exists():
        raise ValueError('输出目录已存在但没有完整计划，请检查，脚本不会覆盖: ' + str(OUT))
    OUT.mkdir(parents=True)
    snapshot = OUT / 'source'
    files = [p for p in SOURCE.rglob('*') if p.is_file() and p.suffix in ('.py', '.json', '.yaml', '.yml', '.txt')
             and not any(x in ('.git', '__pycache__', 'data', 'checkpoints', 'checkpoint', '.venv', 'venv', 'logs') for x in p.relative_to(SOURCE).parts)]
    for p in files:
        target = snapshot / p.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
    (OUT / 'historical_avg.txt').write_text(old_text)
    snapshot_hashes = {str(p.relative_to(snapshot)): digest(p) for p in snapshot.rglob('*') if p.is_file()}
    commands = {}
    configs = {}
    for name, milestones in ARMS:
        arm_cfg = dict(cfg, milestones=milestones, checkpoint_dir=str(OUT / name), trial='lr_ab_' + name + '_seed0')
        configs[name] = {k: arm_cfg[k] for k in options}
        commands[name] = [sys.executable, '-u', 'train_student_avg.py'] + argv_for(options, arm_cfg)
    changed = {k for k in configs['A_code'] if configs['A_code'][k] != configs['B_appendix'][k]}
    if changed != {'milestones', 'checkpoint_dir', 'trial'}:
        raise ValueError('两组存在额外参数差异: ' + str(changed))
    manifest = {'created': datetime.datetime.now().isoformat(), 'historical_log': str(log),
                'historical_metrics': baseline, 'historical_args': cfg, 'source_original': str(SOURCE),
                'source_hashes': snapshot_hashes, 'teacher_hashes': {p: digest(p) for p in teachers.values()},
                'data_hashes': {str(p): digest(p) for p in data_files}, 'commands': commands,
                'configs': configs, 'interpretation': '100/150 multiplied by 0.1; explicit interpretation of appendix ambiguity; not verified author configuration'}
    save_json(OUT / 'manifest.json', manifest)
    print('计划已保存:', OUT)
    print('A: 150/180/210；B: 100/150；两组均从头训练 240 轮 seed0。')


def verify_files(plan):
    snapshot = OUT / 'source'
    actual = {str(p.relative_to(snapshot)): digest(p) for p in snapshot.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    if actual != plan['source_hashes']:
        raise ValueError('实验源码快照已改变，停止运行')
    for group in ('teacher_hashes', 'data_hashes'):
        for path, expected in plan[group].items():
            if digest(path) != expected:
                raise ValueError('输入文件改变: ' + path)


def collect_arm(name):
    logs = sorted((OUT / name).glob('*/*.txt'))
    if not logs:
        return {'completed_epochs': 0, 'last_top1': None, 'best_top1': None, 'best_human_epoch': None, 'curve': []}
    if len(logs) != 1:
        raise ValueError('同一组出现多个日志，需人工检查: ' + name)
    metrics = training_metrics(logs[0].read_text(errors='replace'))
    metrics['log'] = str(logs[0])
    return metrics


def validate_schedule(text, milestones):
    from bisect import bisect_right
    rows = re.findall(r'Epoch:(\d+)\s+lr:([\d.eE+-]+)', text)
    if [int(e) for e, _ in rows] != list(range(240)):
        raise ValueError('没有连续的 240 轮学习率记录')
    for epoch, lr in rows:
        expected = float('%.4f' % (0.05 * 0.1 ** bisect_right(milestones, int(epoch))))
        if float(lr) != expected:
            raise ValueError('实际学习率不符合计划: epoch=%s lr=%s expected=%s' % (epoch, lr, expected))


def environment_info():
    code = ('import torch, torchvision, json; '
            'assert torch.cuda.is_available(), "CUDA unavailable"; '
            'assert torch.cuda.device_count() == 1, "Require one visible GPU"; '
            'print(json.dumps(dict(torch=torch.__version__, torchvision=torchvision.__version__, '
            'cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0))))')
    env = json.loads(subprocess.check_output([sys.executable, '-c', code], text=True))
    env.update(python=sys.version, executable=sys.executable, CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
               PYTHONHASHSEED=os.environ.get('PYTHONHASHSEED'))
    return env


def active_trainers():
    found = []
    for entry in Path('/proc').glob('[0-9]*'):
        try:
            argv = (entry / 'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if any(Path(os.fsdecode(x)).name in ('train_student_avg.py', 'train_student_rl.py', 'strict_train.py', 'probe.py') for x in argv if x):
            found.append(int(entry.name))
    return found


def run():
    import fcntl
    lock = (OUT / 'run.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise ValueError('已有同一实验正在运行，未启动重复任务')
    plan = json.loads((OUT / 'manifest.json').read_text())
    child = None
    try:
        env = environment_info()
        env_path = OUT / 'environment.json'
        if env_path.exists() and json.loads(env_path.read_text()) != env:
            raise ValueError('运行环境与之前记录不同，停止混用环境')
        save_json(env_path, env)
        for name, _ in ARMS:
            done = OUT / (name + '.done.json')
            if done.exists():
                continue
            if (OUT / name).exists():
                raise ValueError(name + ' 已存在未完成结果。旧 AVER 不支持完整续训；请先反馈，不覆盖或自动重跑。')
            busy = active_trainers()
            if busy:
                raise ValueError('发现其他学生训练进程，请避免同时运行: ' + str(busy))
            verify_files(plan)
            state = {'status': 'running', 'arm': name, 'supervisor_pid': os.getpid()}
            save_json(OUT / 'status.json', state)
            with (OUT / (name + '.console.log')).open('x') as stream:
                child = subprocess.Popen(plan['commands'][name], cwd=OUT / 'source', stdout=stream, stderr=subprocess.STDOUT)
                save_json(OUT / 'status.json', dict(state, training_pid=child.pid))
                code = child.wait()
            child = None
            if code:
                raise RuntimeError('%s 训练退出码 %s，查看 %s.console.log' % (name, code, name))
            metrics = collect_arm(name)
            if metrics['completed_epochs'] != 240 or len(metrics['curve']) != 240:
                raise RuntimeError(name + ' 未确认完成全部 240 轮')
            validate_schedule(Path(metrics['log']).read_text(errors='replace'), plan['configs'][name]['milestones'])
            save_json(done, metrics)
        a, b = collect_arm('A_code'), collect_arm('B_appendix')
        if a['curve'][:100] != b['curve'][:100]:
            raise RuntimeError('前 100 轮测试精度不一致，不能视为已验证的学习率对照')
        for epoch in range(100):
            for stage in ('before', 'after'):
                filename = '%03d_%s.json' % (epoch, stage)
                left = json.loads((OUT / 'prefix/A_code' / filename).read_text())
                right = json.loads((OUT / 'prefix/B_appendix' / filename).read_text())
                if left != right:
                    raise RuntimeError('最终核验发现前缀记录不同: ' + filename)
        save_json(OUT / 'status.json', {'status': 'completed', 'prefix_verified_epochs': 100})
        results()
    except BaseException as exc:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()
        save_json(OUT / 'status.json', {'status': 'failed', 'error': str(exc)})
        raise
    finally:
        lock.close()


def results():
    plan = json.loads((OUT / 'manifest.json').read_text())
    rows = [('历史 AVER', plan['historical_metrics'])] + [(name, collect_arm(name)) for name, _ in ARMS]
    print('实验                 已完成   Best Top-1   Last Top-1   Best轮次')
    for name, m in rows:
        print('%-20s %-7s %-12s %-12s %s' % (name, m['completed_epochs'], m['best_top1'], m['last_top1'], m['best_human_epoch']))
    a, b = rows[1][1], rows[2][1]
    if a['completed_epochs'] == b['completed_epochs'] == 240:
        print('B − A：Best %+.2f；Last %+.2f 个百分点' % (b['best_top1'] - a['best_top1'], b['last_top1'] - a['last_top1']))
        diffs = [abs(x[1] - y[1]) for x, y in zip(a['curve'][:100], b['curve'][:100])]
        print('前100轮（相同日程）测试精度最大差：%.4f 个百分点。状态记录核验结果见 status。' % max(diffs))
        print('A复跑 − 历史AVER：Best %+.2f；Last %+.2f 个百分点' % (a['best_top1'] - rows[0][1]['best_top1'], a['last_top1'] - rows[0][1]['last_top1']))
    with (OUT / 'results.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['experiment', 'completed_epochs', 'best_top1', 'last_top1', 'best_human_epoch'])
        for name, m in rows:
            writer.writerow([name] + [m[k] for k in ('completed_epochs', 'best_top1', 'last_top1', 'best_human_epoch')])
    with (OUT / 'curves.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['experiment', 'epoch_zero_based', 'human_epoch', 'test_top1'])
        for name, m in rows:
            for epoch, acc in m['curve']:
                writer.writerow([name, epoch, epoch + 1, acc])


def status():
    state_path = OUT / 'status.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {'status': 'not started'}
    print('状态:', json.dumps(state, ensure_ascii=False))
    if state.get('status') == 'running':
        try:
            os.kill(state['supervisor_pid'], 0)
        except ProcessLookupError:
            print('注意：运行记录中的进程已不存在，需检查日志。')
    for name, _ in ARMS:
        m = collect_arm(name)
        print('%s: 已完成 %s/240；Best=%s；Last=%s' % (name, m['completed_epochs'], m['best_top1'], m['last_top1']))
    print('结果目录:', OUT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'run', 'status', 'results'])
    args = parser.parse_args()
    try:
        globals()[args.mode]()
    except Exception as exc:
        print('ERROR:', exc, file=sys.stderr)
        sys.exit(1)
