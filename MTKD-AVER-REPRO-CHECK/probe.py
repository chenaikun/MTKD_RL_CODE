"""Ten-batch probes of the archived AVER training path; never save model weights."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

BASE = Path(os.environ.get('MTKD_ROOT', '/root/autodl-tmp/mtkd')) / 'checkpoints/aver_lr_ab_seed0'
OUT = BASE.parent / 'aver_repro_check'
LABELS = ('baseline_1', 'baseline_2', 'strict_1', 'strict_2')


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(value):
    import torch
    h = hashlib.sha256()
    def visit(obj):
        if isinstance(obj, torch.Tensor):
            v = obj.detach().cpu().contiguous()
            h.update(str((str(v.dtype), tuple(v.shape))).encode())
            h.update(v.numpy().tobytes())
        elif isinstance(obj, dict):
            for key in sorted(obj):
                h.update(str(key).encode())
                visit(obj[key])
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                visit(item)
        else:
            h.update(repr(obj).encode())
    visit(value)
    return h.hexdigest()


def verify_source():
    manifest = json.loads((BASE / 'manifest.json').read_text())
    for name, expected in manifest['source_hashes'].items():
        if file_hash(BASE / 'source' / name) != expected:
            raise ValueError('源码快照改变: ' + name)
    # Verify the exact teacher files used in the A/B experiment; hashes were
    # recorded then, but teacher weights were not included in the download.
    for name, expected in manifest['teacher_hashes'].items():
        h = hashlib.sha256()
        with Path(name).open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(chunk)
        if h.hexdigest() != expected:
            raise ValueError('教师 checkpoint 改变: ' + name)
    return manifest


class FinishedProbe(Exception):
    pass


def worker(label):
    import torch
    manifest = verify_source()
    strict = label.startswith('strict')
    if not torch.cuda.is_available():
        raise RuntimeError('需要原云端 GPU 环境')
    if strict:
        torch.use_deterministic_algorithms(True)
    sys.path.insert(0, str(BASE / 'source'))
    runner = importlib.import_module('train_student_avg')
    train = runner.train_avg
    payload = {'label': label, 'strict': strict, 'torch': torch.__version__,
               'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
               'CUBLAS_WORKSPACE_CONFIG': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
               'batches': [], 'status': 'running'}
    result = OUT / (label + '.json')

    def inspected_train(loader, model, criterion_list, optimizer, epoch, device,
                        args, feat_trans, teachers):
        payload['initial'] = {
            'student': fingerprint(model.state_dict()),
            'adapter': fingerprint(feat_trans.state_dict()),
            'teachers': fingerprint([m.state_dict() for m in teachers]),
            'torch_rng': fingerprint([torch.get_rng_state()] + torch.cuda.get_rng_state_all()),
        }
        payload['settings'] = {'seed': args.seed, 'workers': args.workers,
                               'cudnn_deterministic': torch.backends.cudnn.deterministic,
                               'cudnn_benchmark': torch.backends.cudnn.benchmark,
                               'all_deterministic': torch.are_deterministic_algorithms_enabled()}
        step = optimizer.step
        current = {}

        def student_hook(module, inputs, output):
            current['student_outputs'] = fingerprint(output)

        def adapter_hook(module, inputs, output):
            current['adapter_outputs'] = fingerprint(output)

        def observed_step(*a, **kw):
            params = [p for group in optimizer.param_groups for p in group['params']]
            current['gradients'] = fingerprint([p.grad for p in params])
            returned = step(*a, **kw)
            current['updated_student'] = fingerprint(model.state_dict())
            current['updated_adapter'] = fingerprint(feat_trans.state_dict())
            current['optimizer'] = fingerprint(optimizer.state_dict())
            write_json(result, payload)
            return returned

        class Loader:
            def __len__(self):
                return len(loader)

            def __iter__(self):
                nonlocal current
                iterator = iter(loader)
                for batch_idx in range(10):
                    inputs, targets = next(iterator)
                    current = {'batch_idx': batch_idx, 'inputs': fingerprint(inputs),
                               'targets': fingerprint(targets),
                               'torch_rng': fingerprint([torch.get_rng_state()] + torch.cuda.get_rng_state_all())}
                    payload['batches'].append(current)
                    write_json(result, payload)
                    yield inputs, targets
                raise FinishedProbe()

        handles = [model.register_forward_hook(student_hook), feat_trans.register_forward_hook(adapter_hook)]
        optimizer.step = observed_step
        try:
            return train(Loader(), model, criterion_list, optimizer, epoch, device, args, feat_trans, teachers)
        finally:
            optimizer.step = step
            for handle in handles:
                handle.remove()

    runner.train_avg = inspected_train
    # Manifest prefix is [python, '-u', 'train_student_avg.py'].
    # sys.argv[0] is supplied below; forward only the training options.
    argv = list(manifest['commands']['A_code'][3:])
    for flag, value in [('--checkpoint-dir', str(OUT / label)), ('--trial', label)]:
        index = argv.index(flag)
        argv[index + 1] = value
    sys.argv = [str(BASE / 'source/train_student_avg.py')] + argv
    try:
        runner.main()
        raise RuntimeError('未按预期在第 10 个 batch 后停止')
    except FinishedProbe:
        payload['status'] = 'completed_10_batches'
    except Exception as exc:
        payload.update(status='error', error=str(exc), traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        write_json(result, payload)


def compare(a, b):
    for name in ('student', 'adapter', 'teachers', 'torch_rng'):
        x, y = a.get('initial', {}).get(name), b.get('initial', {}).get(name)
        if x is None or y is None:
            return '初始化记录不完整，查看错误'
        if x != y:
            return '初始化阶段不同: ' + name
    stages = ('inputs', 'targets', 'torch_rng', 'student_outputs', 'adapter_outputs',
              'gradients', 'updated_student', 'updated_adapter', 'optimizer')
    for x, y in zip(a['batches'], b['batches']):
        for name in stages:
            if name not in x or name not in y:
                return '记录不完整，查看错误: batch=%s %s' % (x['batch_idx'], name)
            if x[name] != y[name]:
                return '首次可观测差异: batch_idx=%s, %s' % (x['batch_idx'], name)
    if a['status'] == b['status'] == 'completed_10_batches' and len(a['batches']) == len(b['batches']) == 10:
        return '前 10 个 batch 的已记录张量和状态哈希全部一致'
    return '未完整完成两次 10-batch 检查'


def summary():
    for prefix in ('baseline', 'strict'):
        paths = [OUT / (prefix + '_' + str(i) + '.json') for i in (1, 2)]
        if all(p.exists() for p in paths):
            records = [json.loads(p.read_text()) for p in paths]
            print(prefix + ': ' + compare(*records))
        for p in paths:
            if p.exists():
                rec = json.loads(p.read_text())
                if rec.get('error'):
                    print(p.stem + ' 错误: ' + rec['error'][:1600])
    print('诊断目录:', OUT)


def run():
    if OUT.exists():
        raise RuntimeError('诊断目录已存在，避免覆盖或重复运行: ' + str(OUT))
    verify_source()
    OUT.mkdir()
    for label in LABELS:
        env = dict(os.environ)
        if label.startswith('strict'):
            env['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        with (OUT / (label + '.log')).open('w') as stream:
            code = subprocess.call([sys.executable, '-u', str(Path(__file__).resolve()), 'worker', '--label', label],
                                   env=env, stdout=stream, stderr=subprocess.STDOUT)
        record = OUT / (label + '.json')
        if code or not record.exists():
            raise RuntimeError(label + ' 启动失败，请查看对应 .log')
        rec = json.loads(record.read_text())
        if rec['status'] == 'error':
            # A strict-mode unsupported-operation error is useful evidence;
            # do not disable the safeguard or silently change training ops.
            break
    summary()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['run', 'worker', 'summary'])
    parser.add_argument('--label', choices=LABELS)
    args = parser.parse_args()
    if args.mode == 'worker':
        if args.label is None:
            parser.error('worker requires --label')
        worker(args.label)
    else:
        globals()[args.mode]()
