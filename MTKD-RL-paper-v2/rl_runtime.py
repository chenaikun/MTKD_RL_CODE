"""Training state, reproducibility and diagnostics for the audited v2 runner."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import random

import numpy as np
import torch
from torch import nn


def unwrap(model):
    return model.module if isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel)) else model


def load_model_state(model, state):
    # Accept historical DataParallel student checkpoints, saving bare keys in v2.
    if state and all(key.startswith('module.') for key in state):
        state = {key[7:]: value for key, value in state.items()}
    unwrap(model).load_state_dict(state, strict=True)


def load_checkpoint(path):
    # Our training checkpoints include Python/NumPy RNG state, not just tensors.
    # Only load checkpoints from the user's own experiments / trusted teachers.
    return torch.load(path, map_location='cpu', weights_only=False)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def capture_rng():
    return {
        'python': random.getstate(), 'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])


@contextmanager
def reward_forward_context(*models, forward_rng=None):
    """Use batch statistics, but do not count the reward pass as another BN update.

    Keep the modules' existing train/eval modes. Snapshot BN buffers after the
    actual training pass and restore them even on failure. Reuse the RNG from
    before that training pass (e.g. the same dropout mask), then restore the
    current RNG so reward evaluation cannot alter later batches' randomness.
    """
    rng = capture_rng()
    snapshots = []
    for model in models:
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                for name in ('running_mean', 'running_var', 'num_batches_tracked'):
                    value = getattr(module, name, None)
                    if value is not None:
                        snapshots.append((value, value.detach().clone()))
    try:
        if forward_rng is not None:
            restore_rng(forward_rng)
        with torch.no_grad():
            yield
    finally:
        with torch.no_grad():
            for destination, value in snapshots:
                destination.copy_(value)
        restore_rng(rng)


def build_checkpoint(model, agent, feat_trans, optimizer, agent_optimizer,
                     epoch, acc, best_acc, best_epoch, config, generators,
                     teacher_hashes=None):
    return {
        'format_version': 2, 'epoch': epoch, 'next_epoch': epoch + 1,
        'arch': config['arch'], 'acc': float(acc), 'best_acc': float(best_acc),
        'best_epoch': best_epoch, 'config': config,
        'model': unwrap(model).state_dict(), 'agent': unwrap(agent).state_dict(),
        'feat_trans': unwrap(feat_trans).state_dict(),
        'optimizer': optimizer.state_dict(), 'agent_optimizer': agent_optimizer.state_dict(),
        'rng': capture_rng(),
        'loader_rng': {key: generator.get_state() for key, generator in generators.items()},
        'teacher_hashes': teacher_hashes or {},
    }


def validate_resume_checkpoint(state):
    required = ('next_epoch', 'best_acc', 'best_epoch', 'model', 'agent',
                'feat_trans', 'optimizer', 'agent_optimizer', 'rng', 'loader_rng', 'config')
    if state.get('format_version') != 2 or any(key not in state for key in required):
        raise ValueError('Full resume requires a v2 checkpoint. Legacy checkpoints support '
                         '--evaluate only; do not resume the old 77.87% run into this experiment.')
    if state['next_epoch'] != state['epoch'] + 1:
        raise ValueError('Checkpoint next_epoch is inconsistent with completed epoch.')


def restore_training(state, model, agent, feat_trans, optimizer, agent_optimizer, generators):
    validate_resume_checkpoint(state)
    for module, key in ((model, 'model'), (agent, 'agent'), (feat_trans, 'feat_trans')):
        load_model_state(module, state[key])
    optimizer.load_state_dict(state['optimizer'])
    agent_optimizer.load_state_dict(state['agent_optimizer'])
    for key, generator in generators.items():
        generator.set_state(state['loader_rng'][key].cpu())
    # Restore last, after all module/data initialization and optional teacher tests.
    restore_rng(state['rng'])
    return state['next_epoch'], state['best_acc'], state['best_epoch']


def atomic_save(state, path):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def sha256_file(path):
    result = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


class PolicyStats:
    """Sample-weighted epoch summaries of both heads, not just sample 0."""
    def __init__(self, teacher_num):
        self.teacher_num = teacher_num
        self.count = 0
        self.heads = {}
        self.reward_sum = None
        self.reward_min = None
        self.reward_max = None

    @torch.no_grad()
    def update(self, logits_weights, feature_weights, rewards):
        self.count += rewards.shape[0]
        for name, weights in (('logit', logits_weights), ('feature', feature_weights)):
            weights = weights.detach().double()
            maximum, selected = weights.max(dim=1)
            values = {
                'weight_sum': weights.sum(dim=0),
                'entropy_sum': -(weights * weights.clamp_min(1e-30).log()).sum(),
                'max_weight_sum': maximum.sum(),
                'near_one_hot_count': (maximum >= 0.99).sum(),
                # Ties (e.g. uniform mode) select the lowest index; report ties too.
                'argmax_count': torch.bincount(selected, minlength=self.teacher_num),
                'tie_count': ((weights == maximum[:, None]).sum(1) > 1).sum(),
            }
            if name not in self.heads:
                self.heads[name] = values
            else:
                for key, value in values.items():
                    self.heads[name][key] += value
        rewards = rewards.detach().double()
        summed = rewards.sum(dim=0)
        self.reward_sum = summed if self.reward_sum is None else self.reward_sum + summed
        low, high = rewards.min(dim=0).values, rewards.max(dim=0).values
        self.reward_min = low if self.reward_min is None else torch.minimum(self.reward_min, low)
        self.reward_max = high if self.reward_max is None else torch.maximum(self.reward_max, high)

    def summary(self):
        result = {'samples': self.count}
        for name, values in self.heads.items():
            result[name] = {
                'mean_weights': (values['weight_sum'] / self.count).tolist(),
                'mean_entropy_nats': (values['entropy_sum'] / self.count).item(),
                'mean_max_weight': (values['max_weight_sum'] / self.count).item(),
                'near_one_hot_fraction': (values['near_one_hot_count'] / self.count).item(),
                'argmax_fraction': (values['argmax_count'] / self.count).tolist(),
                'argmax_tie_fraction': (values['tie_count'] / self.count).item(),
            }
        result['reward'] = {'mean_per_teacher': (self.reward_sum / self.count).tolist(),
                            'min_per_teacher': self.reward_min.tolist(),
                            'max_per_teacher': self.reward_max.tolist()}
        return result


def write_policy_stats(args, epoch, stats, agent, agent_steps):
    result = stats.summary()
    result.update(epoch=epoch, human_epoch=epoch + 1, agent_steps=agent_steps,
                  reward_timing=args.reward_timing, weight_mode=args.weight_mode)
    policy = unwrap(agent)
    if getattr(policy, 'dynamic', False):
        result['mixing_logit'] = policy.logit_weight_factor.detach().softmax(0).tolist()
        result['mixing_feature'] = policy.feature_weight_factor.detach().softmax(0).tolist()
    args.logger.info('PolicyStats: ' + json.dumps(result, allow_nan=False))
    if getattr(args, 'checkpoint_dir', None):
        with open(Path(args.checkpoint_dir) / 'policy_stats.jsonl', 'a') as stream:
            stream.write(json.dumps(result, allow_nan=False) + '\n')
    return result
