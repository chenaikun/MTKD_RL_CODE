"""CPU regression tests on the actual training path; no CIFAR download/GPU needed."""
import contextlib
import copy
import io
import json
import logging
from pathlib import Path
import random
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train_loops as loops
import train_student_rl as runner
from models.policy import PolicyTrans
from models.util import TransFeat
from distiller_zoo import FeatureMSELoss
from utils import DistillKL
from rl_runtime import (capture_rng, restore_rng, reward_forward_context, seed_everything,
                        load_checkpoint, load_model_state, PolicyStats, seed_worker)


class Tiny(nn.Module):
    def __init__(self, num_classes=6, dropout=0.0):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 1)
        self.bn = nn.BatchNorm2d(4)
        self.drop = nn.Dropout2d(dropout)
        self.fc = nn.Linear(4, num_classes)

    def forward(self, x, is_feat=False):
        feat = self.drop(self.bn(self.conv(x)).relu())
        embedding = feat.mean((2, 3))
        logits = self.fc(embedding)
        return ([feat, embedding], logits) if is_feat else logits


class RandomData(Dataset):
    """Exercise Python, NumPy and Torch worker RNG, plus shuffled order."""
    def __len__(self):
        return 8

    def __getitem__(self, index):
        value = torch.rand(3, 32, 32) + random.random() + float(np.random.rand())
        return value + index / 10, index % 6


def tiny_loaders(args, generators):
    return tuple(DataLoader(RandomData(), batch_size=args.batch_size,
                            shuffle=(key == 'train'), num_workers=args.workers,
                            generator=generators[key], worker_init_fn=seed_worker)
                 for key in ('train', 'test'))


def args_for_loop(**kwargs):
    logger = logging.getLogger('v2-tests')
    logger.addHandler(logging.NullHandler())
    values = dict(rank=0, logger=logger, gpu=None, lr_type='multistep', init_lr=0.03,
                  milestones=[150, 180, 210], feat_kd='mse', kd_T=4,
                  ce_weight=1, kd_weight=1, feat_weight=5, agent_step=1000,
                  reward_timing='post', weight_mode='policy', print_freq=100,
                  checkpoint_dir=None)
    values.update(kwargs)
    return types.SimpleNamespace(**values)


def fixture(dropout=0.0):
    seed_everything(12)
    model = Tiny(dropout=dropout)
    teachers = [Tiny().eval().requires_grad_(False) for _ in range(2)]
    align = TransFeat((4, 4, 8, 8), [(4, 4, 8, 8)] * 2)
    agent = PolicyTrans([13, 13], 2, dynamic=True)
    optimizer = torch.optim.SGD(list(model.parameters()) + list(align.parameters()), lr=0.03)
    agent_optimizer = torch.optim.SGD(agent.parameters(), lr=0.1)
    batch = (torch.randn(4, 3, 8, 8), torch.arange(4))
    return model, teachers, align, agent, optimizer, agent_optimizer, batch


def assert_tree_equal(testcase, left, right):
    if torch.is_tensor(left):
        testcase.assertTrue(torch.equal(left, right))
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        testcase.assertEqual(set(left), set(right))
        for key in left:
            assert_tree_equal(testcase, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        testcase.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            assert_tree_equal(testcase, a, b)
    else:
        testcase.assertEqual(left, right)


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_post_reward_uses_updated_outputs_and_one_bn_update(self):
        model, teachers, align, agent, opt, aopt, (x, y) = fixture(dropout=0.25)
        args = args_for_loop()
        criterion = DistillKL(4)
        with torch.no_grad():
            tf = [t(x, is_feat=True) for t in teachers]
        tls, tfs = [v[1] for v in tf], [v[0][-2] for v in tf]
        rng_before = capture_rng()
        with reward_forward_context(model, align, forward_rng=rng_before):
            sf, sl = model(x, is_feat=True)
            before = loops.compute_teacher_rewards(args, sl, align(sf[-2]), tls, tfs, y, criterion, FeatureMSELoss())
        captured = []
        real = loops.compute_teacher_rewards
        def capture(*a, **kw):
            value = real(*a, **kw)
            captured.append(value.clone())
            return value
        with patch.object(loops, 'compute_teacher_rewards', capture), contextlib.redirect_stdout(io.StringIO()):
            summary = loops.train([(x, y)], model, [nn.CrossEntropyLoss(), criterion], opt,
                                  0, torch.device('cpu'), args, agent, align, teachers, aopt)
        self.assertEqual(model.bn.num_batches_tracked.item(), 1)
        for bn in [m for m in align.modules() if isinstance(m, nn.BatchNorm2d)]:
            self.assertEqual(bn.num_batches_tracked.item(), 1)
        with reward_forward_context(model, align, forward_rng=rng_before):
            sf, sl = model(x, is_feat=True)
            after = real(args, sl, align(sf[-2]), tls, tfs, y, criterion, FeatureMSELoss())
        torch.testing.assert_close(captured[0], after, rtol=0, atol=0)
        self.assertGreater((captured[0] - before).abs().max().item(), 1e-5)
        self.assertEqual(summary['agent_steps'], 1)
        self.assertEqual(summary['samples'], 4)
        self.assertFalse(captured[0].requires_grad)

    def test_pre_reward_matches_old_outputs(self):
        model, teachers, align, agent, opt, aopt, (x, y) = fixture()
        args = args_for_loop(reward_timing='pre')
        criterion = DistillKL(4)
        with reward_forward_context(model, align):
            sf, sl = model(x, is_feat=True)
            af = align(sf[-2])
            tf = [t(x, is_feat=True) for t in teachers]
            before = loops.compute_teacher_rewards(args, sl, af, [t[1] for t in tf],
                                                   [t[0][-2] for t in tf], y, criterion, FeatureMSELoss())
        captured = []
        real = loops.compute_teacher_rewards
        def capture(*a, **kw):
            value = real(*a, **kw)
            captured.append(value.clone())
            return value
        with patch.object(loops, 'compute_teacher_rewards', capture), contextlib.redirect_stdout(io.StringIO()):
            loops.train([(x, y)], model, [nn.CrossEntropyLoss(), criterion], opt, 0,
                        torch.device('cpu'), args, agent, align, teachers, aopt)
        torch.testing.assert_close(captured[0], before, rtol=0, atol=0)

    def test_uniform_matches_aver_gradients_and_update(self):
        model, teachers, align, agent, opt, aopt, batch = fixture()
        avg_model, avg_align = copy.deepcopy(model), copy.deepcopy(align)
        avg_opt = torch.optim.SGD(list(avg_model.parameters()) + list(avg_align.parameters()), lr=0.03)
        args = args_for_loop(weight_mode='uniform', reward_timing='post')
        criteria = [nn.CrossEntropyLoss(), DistillKL(4)]
        rng = capture_rng()
        with contextlib.redirect_stdout(io.StringIO()):
            loops.train_avg([batch], avg_model, criteria, avg_opt, 1, torch.device('cpu'), args, avg_align, teachers)
            restore_rng(rng)
            with patch.object(aopt, 'step', side_effect=AssertionError('uniform must not train agent')):
                result = loops.train([batch], model, criteria, opt, 1, torch.device('cpu'), args, agent, align, teachers, aopt)
        for first, second in zip(list(model.parameters()) + list(align.parameters()),
                                 list(avg_model.parameters()) + list(avg_align.parameters())):
            torch.testing.assert_close(first.grad, second.grad, atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(first, second, atol=2e-7, rtol=2e-5)
        self.assertEqual(result['agent_steps'], 0)
        self.assertEqual(result['logit']['mean_weights'], [0.5, 0.5])

    def test_reward_context_restores_buffers_rng_and_modes_on_error(self):
        model = Tiny(dropout=0.5).train()
        x = torch.randn(4, 3, 8, 8)
        buffers = {n: b.clone() for n, b in model.named_buffers()}
        rng = capture_rng()
        with self.assertRaisesRegex(RuntimeError, 'probe'):
            with reward_forward_context(model):
                self.assertTrue(model.training)
                model(x)
                random.random(); np.random.rand()
                raise RuntimeError('probe')
        assert_tree_equal(self, buffers, dict(model.named_buffers()))
        assert_tree_equal(self, rng, capture_rng())
        self.assertTrue(model.training)

    def test_transfeat_each_teacher_uses_original_feature(self):
        align = TransFeat((1, 1, 4, 6), [(1, 1, 2, 3), (1, 1, 4, 6)]).eval()
        x = torch.arange(24, dtype=torch.float32).reshape(1, 1, 4, 6)
        with torch.no_grad():
            torch.testing.assert_close(align(x)[1], align.embed1(x), rtol=0, atol=0)

    def test_default_transfeat_unchanged_for_four_equal_teacher_sizes(self):
        align = TransFeat((2, 4, 4, 4), [(2, 4, 8, 8)] * 4).eval()
        x = torch.randn(2, 4, 4, 4)
        previous = x
        with torch.no_grad():
            expected = []
            for i in range(4):
                previous = nn.functional.interpolate(previous, size=(8, 8), mode='bilinear')
                expected.append(getattr(align, 'embed' + str(i))(previous))
            for actual, old in zip(align(x), expected):
                torch.testing.assert_close(actual, old, rtol=0, atol=0)

    def test_legacy_dataparallel_keys(self):
        source, target = Tiny(), Tiny()
        load_model_state(target, nn.DataParallel(source).state_dict())
        assert_tree_equal(self, source.cpu().state_dict(), target.state_dict())

    def test_normalization_and_real_dynamic_update(self):
        sys.path.insert(0, str(ROOT / 'tests'))
        import test_agent_update as checks
        checks.test_reward_normalization_preserves_teacher_order()
        checks.test_high_reward_teacher_weight_increases()
        checks.test_equal_epoch_weights_sum_to_one()

    def test_shared_baseline_does_not_change_gradient(self):
        rewards = torch.tensor([[-1., -2., -3., -4.]], dtype=torch.float64)
        z = torch.randn(1, 4, dtype=torch.float64, requires_grad=True)
        baseline = loops.normalize_rewards(rewards)
        centered = baseline - baseline.mean(dim=1, keepdim=True)
        g1 = torch.autograd.grad(-(z.softmax(1) * baseline).sum(), z)[0]
        g2 = torch.autograd.grad(-(z.softmax(1) * centered).sum(), z)[0]
        torch.testing.assert_close(g1, g2, atol=1e-14, rtol=0)

    def test_stats_count_all_samples_and_mark_uniform_ties(self):
        stats = PolicyStats(2)
        weights = torch.tensor([[1., 0.], [0., 1.], [0.5, 0.5]])
        stats.update(weights, weights, -torch.ones(3, 2))
        report = stats.summary()
        self.assertEqual(report['samples'], 3)
        self.assertEqual(report['logit']['mean_weights'], [0.5, 0.5])
        self.assertAlmostEqual(report['logit']['argmax_tie_fraction'], 1/3, places=6)


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.teachers = self.root / 'teachers'
        self.teachers.mkdir()
        seed_everything(92)
        for name in ('teacher_a', 'teacher_b'):
            torch.save({'model': Tiny(num_classes=100).state_dict()}, self.teachers / (name + '_best.pth'))
        self.registry = patch.dict(runner.model_dict, {'TinyTest': Tiny, 'teacher_a': Tiny, 'teacher_b': Tiny})
        self.loader_patch = patch.object(runner, 'make_loaders', tiny_loaders)
        self.registry.start(); self.loader_patch.start()
        self.base = ['--device', 'cpu', '--arch', 'TinyTest', '--teacher-name-list', 'teacher_a', 'teacher_b',
                     '--teacher-root', str(self.teachers), '--batch-size', '4', '--workers', '0',
                     '--epochs', '3', '--seed', '7', '--dynamic', '--milestones', '1', '2',
                     '--checkpoint-dir', str(self.root / 'checkpoints')]

    def tearDown(self):
        self.loader_patch.stop(); self.registry.stop()
        # Each runner invocation owns a separate logger/file handler.
        for name, logger in list(logging.Logger.manager.loggerDict.items()):
            if name.startswith('v2_') and isinstance(logger, logging.Logger):
                for handler in logger.handlers[:]:
                    handler.close(); logger.removeHandler(handler)
        self.temp.cleanup()

    def run_quiet(self, arguments):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return runner.main(arguments)

    def compare_resume(self, workers):
        args = self.base + ['--workers', str(workers)]
        full = self.run_quiet(args)
        partial = self.run_quiet(args + ['--stop-after-epoch', '1'])
        checkpoint = load_checkpoint(partial['last_checkpoint'])
        self.assertEqual(checkpoint['epoch'], 0)
        self.assertEqual(checkpoint['next_epoch'], 1)
        resumed = self.run_quiet(['--device', 'cpu', '--resume', partial['last_checkpoint']])
        left, right = load_checkpoint(full['last_checkpoint']), load_checkpoint(resumed['last_checkpoint'])
        for key in ('model', 'agent', 'feat_trans', 'optimizer', 'agent_optimizer',
                    'rng', 'loader_rng', 'best_acc', 'best_epoch', 'epoch', 'next_epoch'):
            assert_tree_equal(self, left[key], right[key])
        self.assertEqual(right['next_epoch'], 3)
        rows = [json.loads(line) for line in (Path(resumed['run_dir']) / 'policy_stats.jsonl').read_text().splitlines()]
        self.assertEqual([row['epoch'] for row in rows], [0, 1, 2])

    def test_resume_matches_uninterrupted_all_states(self):
        self.compare_resume(workers=0)

    def test_resume_matches_uninterrupted_with_workers(self):
        self.compare_resume(workers=2)

    def test_evaluate_does_not_load_teachers_or_optimize_legacy_checkpoint(self):
        path = self.root / 'legacy.pth.tar'
        torch.save({'arch': 'TinyTest', 'epoch': 193,
                    'model': nn.DataParallel(Tiny(num_classes=100)).state_dict()}, path)
        with patch.object(runner, 'resolve_teachers', side_effect=AssertionError('teachers loaded')), \
             patch.object(torch.optim.SGD, 'step', side_effect=AssertionError('optimizer used')), \
             patch.object(runner, 'train', side_effect=AssertionError('train called')):
            result = self.run_quiet(['--device', 'cpu', '--resume', str(path), '--evaluate',
                                     '--workers', '0', '--checkpoint-dir', str(self.root / 'eval')])
        self.assertIn('accuracy', result)
        self.assertFalse(list(Path(result['run_dir']).glob('*.pth.tar')))

    def test_legacy_training_resume_rejected(self):
        path = self.root / 'old.pth.tar'
        torch.save({'model': Tiny().state_dict(), 'epoch': 239}, path)
        with self.assertRaisesRegex(ValueError, 'Full resume requires'):
            runner.parse_options(['--resume', str(path)])

    def test_resume_cannot_silently_change_algorithm(self):
        partial = self.run_quiet(self.base + ['--stop-after-epoch', '1'])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.parse_options(['--resume', partial['last_checkpoint'], '--reward-timing', 'pre'])

    def test_resume_recovers_interrupted_checkpoint_save_and_discards_unsaved_stats(self):
        partial = self.run_quiet(self.base + ['--stop-after-epoch', '1'])
        directory = Path(partial['run_dir'])
        (directory / 'TinyTest_best.pth.tar').unlink()
        with (directory / 'policy_stats.jsonl').open('a') as stream:
            stream.write(json.dumps({'epoch': 1, 'unsaved': True}) + '\n')
        resumed = self.run_quiet(['--device', 'cpu', '--resume', partial['last_checkpoint']])
        self.assertTrue((directory / 'TinyTest_best.pth.tar').exists())
        rows = [json.loads(line) for line in (directory / 'policy_stats.jsonl').read_text().splitlines()]
        self.assertEqual([row['epoch'] for row in rows], [0, 1, 2])
        self.assertEqual(load_checkpoint(resumed['last_checkpoint'])['next_epoch'], 3)

    def test_missing_teacher_fails_without_training(self):
        args, _ = runner.parse_options(self.base)
        (self.teachers / 'teacher_b_best.pth').unlink()
        with self.assertRaisesRegex(ValueError, 'Expected exactly one'):
            runner.resolve_teachers(args)

    def test_policy_pre_post_and_uniform_start_from_same_student(self):
        checkpoints = []
        for mode, timing in [('policy', 'pre'), ('policy', 'post'), ('uniform', 'post')]:
            run = self.run_quiet(self.base + ['--stop-after-epoch', '1', '--weight-mode', mode, '--reward-timing', timing])
            checkpoints.append(load_checkpoint(run['last_checkpoint']))
        # Epoch 0 is uniform in all three; the extra reward pass must not perturb
        # student/adapter updates, BN buffers, input order or future RNG streams.
        for state in checkpoints[1:]:
            for key in ('model', 'feat_trans', 'optimizer', 'rng', 'loader_rng'):
                assert_tree_equal(self, checkpoints[0][key], state[key])


class RealArchitectureTests(unittest.TestCase):
    def test_shuffle_and_four_real_teacher_architectures_two_steps(self):
        """Random teacher weights and synthetic images; checks shapes/gradients, not accuracy."""
        torch.set_num_threads(2)
        seed_everything(18)
        student = runner.model_dict['ShuffleV2'](num_classes=100)
        teachers = [runner.model_dict[name](num_classes=100).eval().requires_grad_(False)
                    for name in runner.TEACHERS]
        x = torch.randn(2, 3, 32, 32)
        with torch.no_grad():
            student.eval()
            sf, _ = student(x, is_feat=True)
            teacher_outputs = [teacher(x, is_feat=True) for teacher in teachers]
        sizes = [features[-2].shape for features, _ in teacher_outputs]
        dims = [features[-1].shape[1] + logits.shape[1] + 3 for features, logits in teacher_outputs]
        align = TransFeat(sf[-2].shape, sizes)
        agent = PolicyTrans(dims, 4, dynamic=True)
        optimizer = torch.optim.SGD(list(student.parameters()) + list(align.parameters()), lr=0.05)
        agent_optimizer = torch.optim.SGD(agent.parameters(), lr=0.1)
        args = args_for_loop(init_lr=0.05)
        for epoch in (0, 1):
            with contextlib.redirect_stdout(io.StringIO()):
                report = loops.train([(x, torch.tensor([1, 2]))], student,
                                     [nn.CrossEntropyLoss(), DistillKL(4)], optimizer,
                                     epoch, torch.device('cpu'), args, agent, align, teachers, agent_optimizer)
            self.assertEqual(report['agent_steps'], 1)
            self.assertEqual(report['samples'], 2)
            self.assertTrue(all(np.isfinite(report['reward']['mean_per_teacher'])))
        self.assertTrue(all(torch.isfinite(p).all() for p in student.parameters()))
        self.assertTrue(all(p.grad is None for t in teachers for p in t.parameters()))


if __name__ == '__main__':
    unittest.main(verbosity=2)
