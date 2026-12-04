"""Run the archived AVER entry point with strict computation and prefix checks."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import sys


def fingerprint(value):
    import torch
    import numpy as np
    h = hashlib.sha256()
    def visit(obj):
        if isinstance(obj, torch.Tensor):
            obj = obj.detach().cpu().contiguous()
            h.update(str((str(obj.dtype), tuple(obj.shape))).encode())
            h.update(obj.numpy().tobytes())
        elif isinstance(obj, np.ndarray):
            h.update(str((str(obj.dtype), obj.shape)).encode())
            h.update(obj.tobytes())
        elif isinstance(obj, dict):
            for key in sorted(obj):
                h.update(repr(key).encode())
                visit(obj[key])
        elif isinstance(obj, (tuple, list)):
            for item in obj:
                visit(item)
        else:
            h.update(repr(obj).encode())
    visit(value)
    return h.hexdigest()


def record(output, arm, epoch, stage, value):
    path = output / 'prefix' / arm / ('%03d_%s.json' % (epoch, stage))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, sort_keys=True)
    if arm == 'B_appendix':
        reference = output / 'prefix/A_code' / path.name
        if not reference.exists():
            raise RuntimeError('缺少 A 组前缀记录: ' + str(reference))
        expected = json.loads(reference.read_text())
        if value != expected:
            differences = [key for key in set(value) | set(expected) if value.get(key) != expected.get(key)]
            raise RuntimeError('学习率分叉前状态不同，停止 B 组: epoch=%s stage=%s fields=%s' % (epoch, stage, differences))


def execute(runner, source, output, arm, train_args):
    import torch
    train = runner.train_avg
    old_argv = sys.argv

    def state(model, adapter, optimizer):
        return {
            'student': fingerprint(model.state_dict()),
            'adapter': fingerprint(adapter.state_dict()),
            'optimizer': fingerprint(optimizer.state_dict()),
            'rng': fingerprint((random.getstate(), torch.get_rng_state(), torch.cuda.get_rng_state_all())),
            'modes': fingerprint(([m.training for m in model.modules()], [m.training for m in adapter.modules()])),
            'strict': torch.are_deterministic_algorithms_enabled(),
        }

    def checked(loader, model, criteria, optimizer, epoch, device, args, adapter, teachers):
        if not torch.are_deterministic_algorithms_enabled():
            raise RuntimeError('严格确定性设置被关闭')
        if epoch >= 100:
            return train(loader, model, criteria, optimizer, epoch, device, args, adapter, teachers)
        before = state(model, adapter, optimizer)
        if epoch == 0:
            before['teachers'] = fingerprint([t.state_dict() for t in teachers])
        record(output, arm, epoch, 'before', before)
        input_hash = hashlib.sha256()
        counts = [0, 0]

        class RecordedLoader:
            def __len__(self):
                return len(loader)
            def __iter__(self):
                for batch in loader:
                    input_hash.update(fingerprint(batch).encode())
                    counts[0] += 1
                    counts[1] += len(batch[0])
                    yield batch

        result = train(RecordedLoader(), model, criteria, optimizer, epoch, device, args, adapter, teachers)
        after = state(model, adapter, optimizer)
        after.update(inputs=input_hash.hexdigest(), batches=counts[0], samples=counts[1])
        record(output, arm, epoch, 'after', after)
        print('PREFIX_CHECK epoch=%s arm=%s recorded%s' % (epoch, arm, ' matched_A' if arm == 'B_appendix' else ''), flush=True)
        return result

    runner.train_avg = checked
    sys.argv = [str(source / 'train_student_avg.py')] + train_args
    try:
        return runner.main()
    finally:
        runner.train_avg = train
        sys.argv = old_argv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arm', choices=['A_code', 'B_appendix'], required=True)
    parser.add_argument('training', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.training or args.training[0] != '--':
        parser.error('training options must follow --')
    # Set before importing torch or creating any CUDA context.
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('需要单张可见 CUDA GPU')
    torch.use_deterministic_algorithms(True)
    sys.path.insert(0, str(args.source))
    runner = importlib.import_module('train_student_avg')
    print('STRICT: deterministic_algorithms=True CUBLAS_WORKSPACE_CONFIG=:4096:8', flush=True)
    execute(runner, args.source, args.output, args.arm, args.training[1:])


if __name__ == '__main__':
    main()
