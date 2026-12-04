import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import torch
import strict_train as s
import experiment as e


class StrictTests(unittest.TestCase):
    def setUp(self):
        self.old_strict = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)

    def tearDown(self):
        torch.use_deterministic_algorithms(self.old_strict)

    def runner(self, alter_epoch=None):
        runner = types.ModuleType('train_student_avg')
        def train(loader, model, criteria, optimizer, epoch, device, args, adapter, teachers):
            # Deliberately different schedules begin at zero-based epoch 100.
            optimizer.param_groups[0]['lr'] = .01 if epoch < 100 or args.trial == 'A_code' else .001
            for x, y in loader:
                optimizer.zero_grad()
                loss = (adapter(model(x)) - y).square().mean()
                loss.backward()
                if epoch == alter_epoch:
                    next(model.parameters()).grad.add_(.1)
                optimizer.step()
        def main():
            parser = argparse.ArgumentParser()
            parser.add_argument('--trial', required=True)
            parser.add_argument('--epochs', type=int, default=101)
            args = parser.parse_args()
            random.seed(0)
            torch.manual_seed(0)
            model, adapter = torch.nn.Linear(2, 2), torch.nn.Linear(2, 1)
            teachers = [torch.nn.Linear(2, 1)]
            optimizer = torch.optim.SGD(list(model.parameters()) + list(adapter.parameters()), lr=.01, momentum=.9)
            for epoch in range(args.epochs):
                loader = [(torch.randn(3, 2), torch.randn(3, 1)) for _ in range(2)]
                runner.train_avg(loader, model, None, optimizer, epoch, 'cpu', args, adapter, teachers)
        runner.train_avg, runner.main = train, main
        return runner

    def test_prefix_100_epochs_match_and_schedule_divergence_allowed(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            out = Path(temp)
            original = list(sys.argv)
            for arm in ['A_code', 'B_appendix']:
                s.execute(self.runner(), out, out, arm, ['--trial', arm])
            self.assertEqual(sys.argv, original)
            self.assertEqual(len(list((out/'prefix/B_appendix').glob('*.json'))), 200)
            self.assertFalse((out/'prefix/B_appendix/100_before.json').exists())

    def test_mismatch_stops_b_at_first_affected_epoch(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            out = Path(temp)
            s.execute(self.runner(), out, out, 'A_code', ['--trial', 'A_code', '--epochs', '4'])
            with self.assertRaisesRegex(RuntimeError, 'epoch=1 stage=after'):
                s.execute(self.runner(alter_epoch=1), out, out, 'B_appendix', ['--trial', 'B_appendix', '--epochs', '4'])
            self.assertFalse((out/'prefix/B_appendix/002_before.json').exists())

    def test_disabled_strict_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            torch.use_deterministic_algorithms(False)
            with self.assertRaisesRegex(RuntimeError, '被关闭'):
                s.execute(self.runner(), Path(temp), Path(temp), 'A_code', ['--trial', 'A_code'])

    def test_prepare_uses_archived_options_and_preserves_old_files(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            old, out = root/'old', root/'new'
            (old/'source').mkdir(parents=True)
            source = old/'source/train_student_avg.py'
            source.write_text('# preserved training source\n')
            teacher = root/'teacher.pth'
            teacher.write_bytes(b'teacher fixture')
            data = root/'data'
            data.write_bytes(b'data fixture')
            configs, commands = {}, {}
            for arm, milestones in e.base.ARMS:
                configs[arm] = dict(milestones=milestones, checkpoint_dir=str(old/arm), trial=arm, seed=0, epochs=240)
                commands[arm] = ['python', '-u', 'train_student_avg.py', '--checkpoint-dir', str(old/arm), '--trial', arm, '--seed', '0', '--epochs', '240', '--milestones'] + list(map(str, milestones))
            plan = dict(source_hashes={'train_student_avg.py': e.base.digest(source)}, teacher_hashes={str(teacher):e.base.digest(teacher)}, data_hashes={str(data):e.base.digest(data)}, configs=configs, commands=commands)
            manifest = old/'manifest.json'
            manifest.write_text(json.dumps(plan))
            prior = manifest.read_bytes()
            with patch.multiple(e, OLD=old, OUT=out), patch.object(e.base, 'OUT', out):
                e.prepare()
                new = json.loads((out/'manifest.json').read_text())
                for arm, cmd in new['commands'].items():
                    flags = cmd[cmd.index('--')+1:]
                    parser = argparse.ArgumentParser()
                    parser.add_argument('--checkpoint-dir')
                    parser.add_argument('--trial')
                    parser.add_argument('--seed', type=int)
                    parser.add_argument('--epochs', type=int)
                    parser.add_argument('--milestones', nargs='+', type=int)
                    args = parser.parse_args(flags)
                    self.assertEqual(vars(args), new['configs'][arm])
                e.prepare()
                self.assertEqual(manifest.read_bytes(), prior)
                self.assertEqual((out/'source/train_student_avg.py').read_bytes(), source.read_bytes())
                teacher.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, '输入文件改变'):
                    e.prepare()

    def test_supervisor_runs_two_children_and_verifies_prefix(self):
        # Real subprocess supervision, synthetic logs/state records; no GPU claim.
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            out = Path(temp)
            source = out/'source'
            source.mkdir()
            child = source/'fixture.py'
            child.write_text('''import json, sys
from pathlib import Path
from bisect import bisect_right
out, arm = Path(sys.argv[1]), sys.argv[2]
milestones = [150,180,210] if arm == 'A_code' else [100,150]
dest = out/arm/'run'
dest.mkdir(parents=True)
prefix = out/'prefix'/arm
prefix.mkdir(parents=True)
with (dest/'train.txt').open('w') as stream:
    for epoch in range(240):
        stream.write('Epoch:%s lr:%.4f\\n' % (epoch, .05*.1**bisect_right(milestones,epoch)))
        stream.write('Test epoch:%s Test_loss_cls:1\\nTest top-1 accuracy: 78\\n' % epoch)
        if epoch < 100:
            for stage in ['before','after']:
                (prefix/('%03d_%s.json' % (epoch,stage))).write_text(json.dumps({'epoch':epoch}))
''')
            plan = dict(source_hashes={'fixture.py':e.base.digest(child)}, teacher_hashes={}, data_hashes={},
                        historical_metrics=dict(completed_epochs=240,last_top1=78.09,best_top1=78.38,best_human_epoch=210,curve=[]),
                        commands={arm:[sys.executable, str(child), str(out), arm] for arm,_ in e.base.ARMS},
                        configs={arm:dict(milestones=milestones) for arm,milestones in e.base.ARMS})
            (out/'manifest.json').write_text(json.dumps(plan))
            with patch.object(e.base,'OUT',out), patch.object(e.base,'environment_info',return_value={'fixture':True}), patch.object(e.base,'active_trainers',return_value=[]):
                e.base.run()
                status = json.loads((out/'status.json').read_text())
                self.assertEqual(status, {'status':'completed','prefix_verified_epochs':100})
                self.assertEqual(e.base.collect_arm('B_appendix')['completed_epochs'],240)
                (out/'prefix/B_appendix/099_after.json').write_text('{}')
                with self.assertRaisesRegex(RuntimeError, '前缀记录不同'):
                    e.base.run()
                self.assertEqual(json.loads((out/'status.json').read_text())['status'],'failed')


if __name__ == '__main__':
    unittest.main(verbosity=2)
