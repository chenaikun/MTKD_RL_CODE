"""Audited CIFAR-100 runner for one GPU (or CPU regression tests).

v2 is an explicit interpretation/fix of paper-v1, not a strict paper replica.
Keep pre/post/uniform controls in this same entry point for matched initialization.
"""
import argparse
import datetime
import json
from pathlib import Path
import sys

import torch
from torch import nn

from models import model_dict
from models.util import TransFeat
from train_loops import train, test
from utils import DistillKL, set_logger
from rl_runtime import (atomic_save, build_checkpoint, load_checkpoint, load_model_state,
                        restore_training, seed_everything, seed_worker, sha256_file,
                        validate_resume_checkpoint)


TEACHERS = ['RegNetY_400MF', 'RegNetX_400MF', 'resnet32x4', 'wrn_28_4']
CONFIG_KEYS = ('data', 'arch', 'dataset', 'teacher_root', 'teacher_name_list',
               'workers', 'batch_size', 'epochs', 'seed', 'dynamic', 'init_lr',
               'momentum', 'weight_decay', 'milestones', 'lr_type', 'feat_kd',
               'kd_T', 'ce_weight', 'kd_weight', 'feat_weight', 'agent_step',
               'agent_lr', 'reward_timing', 'weight_mode')


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='/root/autodl-tmp/mtkd/data')
    parser.add_argument('--arch', '-a', default='ShuffleV2')
    parser.add_argument('--dataset', default='cifar100', choices=['cifar100'])
    parser.add_argument('--teacher-root', default='/root/autodl-tmp/mtkd/checkpoints/official_teachers/teachers/models')
    parser.add_argument('--teacher-name-list', nargs='+', default=TEACHERS)
    parser.add_argument('--workers', '-j', type=int, default=8)
    parser.add_argument('--batch-size', '-b', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=240, help='planned total; retain 240 for resumable short runs')
    parser.add_argument('--stop-after-epoch', type=int, help='stop after this many completed epochs, keeping the full schedule')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dynamic', action='store_true')
    parser.add_argument('--init-lr', type=float, default=0.05)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight-decay', '--wd', type=float, default=1e-4, dest='weight_decay')
    parser.add_argument('--milestones', type=int, nargs='+', default=[150, 180, 210])
    parser.add_argument('--lr-type', choices=['multistep', 'cosine'], default='multistep')
    parser.add_argument('--feat-kd', choices=['mse', 'kl'], default='mse')
    parser.add_argument('--kd-T', type=int, default=4)
    parser.add_argument('--ce-weight', type=float, default=1)
    parser.add_argument('--kd-weight', type=float, default=1)
    parser.add_argument('--feat-weight', type=float, default=5)
    parser.add_argument('--agent-step', type=int, default=1000)
    parser.add_argument('--agent-lr', type=float, default=0.1)
    parser.add_argument('--reward-timing', choices=['pre', 'post'], default='post')
    parser.add_argument('--weight-mode', choices=['policy', 'uniform'], default='policy')
    parser.add_argument('--checkpoint-dir', default='./checkpoint_v2')
    parser.add_argument('--trial', default='v2_seed0')
    parser.add_argument('--resume', default='', help='v2: full epoch-boundary resume; legacy: evaluation only')
    parser.add_argument('--evaluate', '-e', action='store_true')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--print-freq', '-p', type=int, default=50)
    # Accept old one-GPU launch flags, rejecting unsupported distributed training.
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--world-size', type=int, default=1)
    parser.add_argument('--dist-backend', default='nccl')
    return parser


def parse_options(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = make_parser()
    args = parser.parse_args(argv)
    checkpoint = load_checkpoint(args.resume) if args.resume else None
    if checkpoint is not None and not args.evaluate:
        validate_resume_checkpoint(checkpoint)
        explicit = {action.dest for action in parser._actions
                    if any(token.split('=')[0] in action.option_strings for token in argv)}
        for key in CONFIG_KEYS:
            saved = checkpoint['config'][key]
            if key in explicit and getattr(args, key) != saved:
                parser.error('Resume configuration differs for {}: {} != {}. '
                             'Start a new run for ablations.'.format(key, getattr(args, key), saved))
            setattr(args, key, saved)
    elif checkpoint is not None and args.evaluate:
        if checkpoint.get('arch') and not any(v in ('--arch', '-a') or v.startswith('--arch=') for v in argv):
            args.arch = checkpoint['arch']
        # Evaluation uses the original data root unless the caller overrides it.
        if checkpoint.get('config') and not any(v == '--data' or v.startswith('--data=') for v in argv):
            args.data = checkpoint['config']['data']
    if args.evaluate and checkpoint is None:
        parser.error('--evaluate requires --resume PATH')
    if args.rank != 0 or args.world_size != 1:
        parser.error('v2 supports one GPU per process only; use --rank 0 --world-size 1.')
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0 or args.agent_step < 1 or args.print_freq < 1:
        parser.error('epochs/batch-size/agent-step/print-freq must be positive; workers must be nonnegative')
    if args.stop_after_epoch is not None and not 1 <= args.stop_after_epoch <= args.epochs:
        parser.error('--stop-after-epoch must be between 1 and --epochs')
    if len(args.teacher_name_list) < 2 or len(set(args.teacher_name_list)) != len(args.teacher_name_list):
        parser.error('Use at least two distinct teacher names')
    if args.milestones != sorted(args.milestones) or min(args.milestones) < 0:
        parser.error('milestones must be nonnegative and sorted')
    if args.kd_T <= 0 or args.init_lr <= 0 or args.agent_lr <= 0:
        parser.error('temperature and learning rates must be positive')
    return args, checkpoint


def resolve_teachers(args):
    root = Path(args.teacher_root)
    paths = {}
    for name in args.teacher_name_list:
        matches = sorted(root.rglob(name + '_best.pth'))
        if len(matches) != 1:
            raise ValueError('Expected exactly one {}_best.pth under {}, found {}: {}'.format(
                name, root, len(matches), matches))
        paths[name] = matches[0]
    return paths


def make_loaders(args, generators):
    # Lazy import: --help and synthetic CPU tests do not require torchvision.
    from dataset.cifar100 import get_cifar100_dataloaders
    return get_cifar100_dataloaders(
        args.data, batch_size=args.batch_size, num_workers=args.workers,
        train_generator=generators['train'], test_generator=generators['test'],
        worker_init_fn=seed_worker)


def build_modules(args, device, teacher_paths):
    teachers = []
    for name in args.teacher_name_list:
        teacher = model_dict[name](num_classes=100).to(device)
        load_model_state(teacher, load_checkpoint(teacher_paths[name])['model'])
        teacher.eval().requires_grad_(False)
        teachers.append(teacher)
    student = model_dict[args.arch](num_classes=100).to(device)
    # Preserve v1's construction order and random shape-probe inputs.
    with torch.no_grad():
        probe = torch.rand(1, 3, 32, 32, device=device)
        teacher_features = [teacher(probe, is_feat=True) for teacher in teachers]
        dims = [features[-1].shape[1] + logits.shape[1] + 3 for features, logits in teacher_features]
        teacher_sizes = [features[-2].shape for features, _ in teacher_features]
    agent = model_dict['PolicyTrans'](dims, len(teachers), args.dynamic).to(device)
    student.eval()
    with torch.no_grad():
        student_features, _ = student(torch.rand(1, 3, 32, 32, device=device), is_feat=True)
    align = TransFeat(student_features[-2].shape, teacher_sizes).to(device)
    return student, teachers, agent, align


def source_hashes():
    root = Path(__file__).resolve().parent
    return {str(path.relative_to(root)): sha256_file(path)
            for path in sorted(root.rglob('*.py')) if '__pycache__' not in path.parts}


def main(argv=None):
    args, checkpoint = parse_options(argv)
    if args.device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable. Use the cloud GPU environment, or --device cpu for tests.')
        torch.cuda.set_device(args.gpu)
        device = torch.device('cuda', args.gpu)
    else:
        device = torch.device('cpu')
    seed_everything(args.seed)
    args.teacher_num = len(args.teacher_name_list)
    config = {key: getattr(args, key) for key in CONFIG_KEYS}
    generators = {key: torch.Generator().manual_seed(args.seed + offset)
                  for offset, key in enumerate(('train', 'test'))}
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if checkpoint is not None and not args.evaluate:
        run_dir = Path(args.resume).resolve().parent
    else:
        label = 'eval' if args.evaluate else args.trial
        run_dir = Path(args.checkpoint_dir).resolve() / ('{}_{}_{}'.format(args.arch, label, timestamp))
        run_dir.mkdir(parents=True, exist_ok=False)
    args.checkpoint_dir = str(run_dir)
    args.logger = set_logger(str(run_dir / ('eval_' + timestamp + '.txt' if args.evaluate else 'train_' + timestamp + '.txt')),
                             name='v2_' + timestamp)
    current_hashes = source_hashes()
    metadata = {'config': config, 'torch': torch.__version__, 'cuda': torch.version.cuda,
                'device': str(device), 'gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                'resume': args.resume, 'stop_after_epoch': args.stop_after_epoch,
                'source_hashes': current_hashes}
    (run_dir / ('invocation_' + timestamp + '.json')).write_text(json.dumps(metadata, indent=2))
    args.logger.info('Run directory: %s', run_dir)
    args.logger.info('Config: %s', json.dumps(config))
    args.logger.info('Reward protocol: %s; post uses train-mode batch statistics, restores BN buffers and RNG.', args.reward_timing)
    criterion_ce = nn.CrossEntropyLoss().to(device)

    if args.evaluate:
        # No teacher loading, policy construction, optimizer or training in this branch.
        model = model_dict[args.arch](num_classes=100).to(device)
        load_model_state(model, checkpoint['model'])
        _, test_loader = make_loaders(args, generators)
        acc = test(checkpoint.get('epoch', -1), model, device, test_loader, criterion_ce, args)
        args.logger.info('Evaluation-only Top-1: %.4f; checkpoint: %s', acc, args.resume)
        return {'accuracy': acc, 'run_dir': str(run_dir)}

    manifest_path = run_dir / 'source_hashes.json'
    if checkpoint is not None and manifest_path.exists() and json.loads(manifest_path.read_text()) != current_hashes:
        raise ValueError('Source changed since this run began. Preserve the experiment; start a new run.')
    paths = resolve_teachers(args)
    teacher_hashes = {name: sha256_file(path) for name, path in paths.items()}
    if checkpoint is not None and checkpoint.get('teacher_hashes') != teacher_hashes:
        raise ValueError('Teacher checkpoint contents differ from the saved run')
    (run_dir / 'teachers.json').write_text(json.dumps({name: {'path': str(path), 'sha256': teacher_hashes[name]}
                                                     for name, path in paths.items()}, indent=2))
    manifest_path.write_text(json.dumps(current_hashes, indent=2))
    model, teachers, agent, feat_trans = build_modules(args, device, paths)
    optimizer = torch.optim.SGD(list(model.parameters()) + list(feat_trans.parameters()),
                                lr=args.init_lr, momentum=args.momentum,
                                weight_decay=args.weight_decay, nesterov=True)
    agent_optimizer = torch.optim.SGD(agent.parameters(), lr=args.agent_lr)
    criterion_list = nn.ModuleList([criterion_ce, DistillKL(args.kd_T).to(device)])
    train_loader, test_loader = make_loaders(args, generators)
    start_epoch, best_acc, best_epoch = 0, -1.0, -1
    best_path = run_dir / (args.arch + '_best.pth.tar')
    last_path = run_dir / (args.arch + '.pth.tar')
    if checkpoint is not None:
        if last_path.exists() and load_checkpoint(last_path)['next_epoch'] > checkpoint['next_epoch']:
            raise ValueError('A newer last checkpoint exists. Resume that file to avoid rolling back this run.')
        saved_best = load_checkpoint(best_path) if best_path.exists() else None
        best_matches = (saved_best is not None and saved_best['epoch'] == checkpoint['best_epoch']
                        and saved_best['acc'] == checkpoint['best_acc'])
        if not best_matches:
            if checkpoint['epoch'] == checkpoint['best_epoch'] and checkpoint['acc'] == checkpoint['best_acc']:
                atomic_save(checkpoint, best_path)
                args.logger.info('Recovered best checkpoint from last checkpoint.')
            else:
                raise ValueError('Sibling best checkpoint is missing/inconsistent. Restore it before resuming.')
        start_epoch, best_acc, best_epoch = restore_training(
            checkpoint, model, agent, feat_trans, optimizer, agent_optimizer, generators)
        args.logger.info('Resumed: next epoch=%s (human %s), best=%.4f at human epoch=%s',
                         start_epoch, start_epoch + 1, best_acc, best_epoch + 1)
        # Drop telemetry from an interrupted, unsaved epoch before re-running it.
        stats_path = run_dir / 'policy_stats.jsonl'
        if stats_path.exists():
            rows = [json.loads(line) for line in stats_path.read_text().splitlines() if line.strip()]
            stats_path.write_text(''.join(json.dumps(row) + '\n' for row in rows if row['epoch'] < start_epoch))
    else:
        teacher_acc = [test(0, teacher, device, test_loader, criterion_ce, args, verbose=False) for teacher in teachers]
        args.logger.info('Teacher accuracy: %s', teacher_acc)
    stop_epoch = args.stop_after_epoch or args.epochs
    if stop_epoch < start_epoch:
        raise ValueError('Stop epoch precedes the resume checkpoint')
    for epoch in range(start_epoch, stop_epoch):
        train(train_loader, model, criterion_list, optimizer, epoch, device,
              args, agent, feat_trans, teachers, agent_optimizer)
        acc = test(epoch, model, device, test_loader, criterion_ce, args)
        is_best = acc > best_acc
        if is_best:
            best_acc, best_epoch = acc, epoch
        state = build_checkpoint(model, agent, feat_trans, optimizer, agent_optimizer,
                                 epoch, acc, best_acc, best_epoch, config, generators, teacher_hashes)
        atomic_save(state, last_path)
        if is_best:
            atomic_save(state, best_path)
        (run_dir.parent / 'LAST_CHECKPOINT.txt').write_text(str(last_path) + '\n')
        args.logger.info('Checkpoint: completed=%s/%s best=%.4f (human epoch %s)',
                         epoch + 1, args.epochs, best_acc, best_epoch + 1)
    if best_path.exists():
        best = load_checkpoint(best_path)
        load_model_state(model, best['model'])
        args.logger.info('Evaluate the best model: saved human epoch=%s', best['epoch'] + 1)
        best_acc = test(best['epoch'], model, device, test_loader, criterion_ce, args)
        args.logger.info('Test top-1 best_accuracy: %.4f', best_acc)
    args.logger.info('Run stopped after %s/%s planned epochs. Last checkpoint: %s', stop_epoch, args.epochs, last_path)
    return {'best_acc': best_acc, 'best_epoch': best_epoch, 'last_checkpoint': str(last_path), 'run_dir': str(run_dir)}


if __name__ == '__main__':
    main()
