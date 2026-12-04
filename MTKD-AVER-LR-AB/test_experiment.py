import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import experiment as e


class ExperimentTests(unittest.TestCase):
    def test_safe_namespace_and_logger(self):
        text = 'Args:Namespace(seed=0, milestones=[150, 180, 210], logger=<Logger experiments (INFO)>)\n'
        self.assertEqual(e.namespace(text)['milestones'], [150, 180, 210])
        with self.assertRaises((ValueError, SyntaxError)):
            e.namespace("Args:Namespace(seed=__import__('os').system('false'))")

    def test_metrics_excludes_final_best_retest_and_rejects_gaps(self):
        text = ('Test epoch:0\t Test_loss_cls:1.0\nTest top-1 accuracy: 78.38\n'
                'Test epoch:1\t Test_loss_cls:1.1\nTest top-1 accuracy: 78.09\n'
                'Evaluate the best model:\n'
                'Test epoch:1\t Test_loss_cls:1.0\nTest top-1 accuracy: 78.38\n')
        result = e.training_metrics(text)
        self.assertEqual((result['best_top1'], result['last_top1'], result['best_human_epoch']), (78.38, 78.09, 1))
        with self.assertRaises(ValueError):
            e.training_metrics(text.replace('Test epoch:0', 'Test epoch:2'))

    def test_schedule_detects_wrong_nodes(self):
        from bisect import bisect_right
        text = '\n'.join('Epoch:%s\t lr:%.4f' % (epoch, .05 * .1 ** bisect_right([150, 180, 210], epoch)) for epoch in range(240))
        e.validate_schedule(text, [150, 180, 210])
        with self.assertRaises(ValueError):
            e.validate_schedule(text, [100, 150])

    def test_end_to_end_plan_run_and_immutability(self):
        # Fixture exercises the actual supervisor/subprocess/manifest flow;
        # synthetic metrics do not validate GPU or CIFAR accuracy.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'MTKD-RL'
            source.mkdir()
            defaults = dict(data=str(root / 'data'), arch='ShuffleV2', seed=0, epochs=240,
                            teacher_name_list=e.TEACHERS, batch_size=64, start_epoch=0,
                            init_lr=.05, lr_type='multistep', milestones=[150, 180, 210],
                            feat_kd='mse', kd_T=4, ce_weight=1, kd_weight=1, feat_weight=5,
                            weight_decay=.0001, resume='', evaluate=False, pretrained=False,
                            dummy=False, multiprocessing_distributed=False, world_size=1, rank=0,
                            checkpoint_dir=str(root / 'old'), trial='avg_seed0', gpu=None)
            definitions = []
            for key, value in defaults.items():
                flag = '--' + key.replace('_', '-')
                if isinstance(value, bool):
                    definitions.append('parser.add_argument(%r, action="store_true")' % flag)
                elif isinstance(value, list):
                    definitions.append('parser.add_argument(%r, nargs="+", type=%s)' % (flag, 'int' if key == 'milestones' else 'str'))
                else:
                    typ = 'int' if isinstance(value, int) else 'float' if isinstance(value, float) else 'str'
                    definitions.append('parser.add_argument(%r, type=%s)' % (flag, typ))
            trainer = '''import argparse
from pathlib import Path
from bisect import bisect_right
parser = argparse.ArgumentParser()
DEFINITIONS
args = parser.parse_args()
dest = Path(args.checkpoint_dir) / 'run'
dest.mkdir(parents=True)
with (dest / 'train.txt').open('w') as f:
    for epoch in range(args.epochs):
        f.write('Epoch:%s\\t lr:%.4f\\n' % (epoch, .05 * .1 ** bisect_right(args.milestones, epoch)))
        f.write('Test epoch:%s\\t Test_loss_cls:1.0\\nTest top-1 accuracy: %s\\n' % (epoch, 70 + epoch / 100))
    f.write('Evaluate the best model:\\nTest epoch:239\\t Test_loss_cls:1.0\\nTest top-1 accuracy: 72.39\\n')
'''.replace('DEFINITIONS', '\n'.join(definitions))
            (source / 'train_student_avg.py').write_text(trainer)
            table = {}
            for name in e.TEACHERS:
                p = root / (name + '.pth')
                p.write_bytes(b'teacher fixture')
                table[name] = str(p)
            (source / 'setting.py').write_text('teacher_model_path_dict = ' + repr(table))
            data = root / 'data/cifar-100-python'
            data.mkdir(parents=True)
            for name in ('train', 'test', 'meta'):
                (data / name).write_bytes(b'data fixture')
            logs = root / 'checkpoints/student_avg_full/old'
            logs.mkdir(parents=True)
            log = 'Args:Namespace(' + ', '.join('%s=%r' % x for x in defaults.items()) + ')\n'
            log += '\n'.join('Test epoch:%s\t Test_loss_cls:1.0\nTest top-1 accuracy: %s' % (n, 78.38 if n == 209 else 78.09) for n in range(240))
            (logs / 'old.txt').write_text(log)
            out = root / 'checkpoints/aver_lr_ab_seed0'
            with patch.multiple(e, ROOT=root, SOURCE=source, OUT=out), patch.object(e, 'environment_info', return_value={'test': True}), patch.object(e, 'active_trainers', return_value=[]), redirect_stdout(io.StringIO()):
                e.prepare()
                plan = json.loads((out / 'manifest.json').read_text())
                self.assertEqual({k for k in plan['configs']['A_code'] if plan['configs']['A_code'][k] != plan['configs']['B_appendix'][k]}, {'milestones', 'trial', 'checkpoint_dir'})
                e.verify_files(plan)
                e.run()
                self.assertEqual(json.loads((out / 'status.json').read_text())['status'], 'completed')
                self.assertEqual(e.collect_arm('A_code')['completed_epochs'], 240)
                self.assertEqual(e.collect_arm('B_appendix')['last_top1'], 72.39)
                self.assertTrue((out / 'results.csv').is_file())
                (out / 'source/setting.py').write_text('# changed')
                with self.assertRaises(ValueError):
                    e.verify_files(plan)
                e.prepare()  # Does not overwrite the existing experiment.
                self.assertEqual((out / 'source/setting.py').read_text(), '# changed')


if __name__ == '__main__':
    unittest.main(verbosity=2)
