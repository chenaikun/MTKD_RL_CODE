import argparse
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import torch
import probe


class ProbeTests(unittest.TestCase):
    def test_fingerprint_changes_with_values(self):
        x = torch.tensor([1., 2.])
        self.assertEqual(probe.fingerprint(x), probe.fingerprint(x.clone()))
        self.assertNotEqual(probe.fingerprint(x), probe.fingerprint(x + 1))

    def test_worker_stops_and_records_ten_batches(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)
            calls = []
            runner = types.ModuleType('train_student_avg')
            def train(loader, model, criteria, optimizer, epoch, device, args, adapter, teachers):
                for inputs, target in loader:
                    optimizer.zero_grad()
                    loss = (adapter(model(inputs)) - target).square().mean()
                    loss.backward()
                    optimizer.step()
                    calls.append(1)
            def main():
                parser = argparse.ArgumentParser()
                parser.add_argument('--checkpoint-dir', required=True)
                parser.add_argument('--trial', required=True)
                parsed = parser.parse_args()
                self.assertIn(parsed.trial, ('baseline_1', 'baseline_2'))
                self.assertEqual(parsed.checkpoint_dir, str(dest / parsed.trial))
                torch.manual_seed(0)
                model = torch.nn.Linear(3, 3)
                adapter = torch.nn.Linear(3, 1)
                teachers = [torch.nn.Linear(3, 1)]
                opt = torch.optim.SGD(list(model.parameters()) + list(adapter.parameters()), lr=.01, momentum=.9)
                loader = [(torch.randn(4, 3), torch.randn(4, 1)) for _ in range(12)]
                args = types.SimpleNamespace(seed=0, workers=0)
                runner.train_avg(loader, model, None, opt, 0, 'cpu', args, adapter, teachers)
            runner.main, runner.train_avg = main, train
            manifest = {'commands': {'A_code': ['python', '-u', 'train_student_avg.py', '--checkpoint-dir', 'unused', '--trial', 'unused']}}
            with patch.object(probe, 'OUT', dest), patch.object(probe, 'verify_source', return_value=manifest), \
                 patch.dict('sys.modules', {'train_student_avg': runner}), patch.object(torch.cuda, 'is_available', return_value=True), \
                 patch.object(torch.cuda, 'get_device_name', return_value='mock CPU'), patch.object(torch.cuda, 'get_rng_state_all', return_value=[]), \
                 patch('sys.argv', ['probe']):
                for label in ['baseline_1', 'baseline_2']:
                    runner.train_avg = train
                    probe.worker(label)
            a = json.loads((dest/'baseline_1.json').read_text())
            b = json.loads((dest/'baseline_2.json').read_text())
            self.assertEqual(len(calls), 20)
            self.assertEqual(a['status'], 'completed_10_batches')
            self.assertIn('全部一致', probe.compare(a, b))
            b['batches'][2]['gradients'] = 'changed'
            self.assertIn('batch_idx=2, gradients', probe.compare(a, b))

    def test_incomplete_not_reported_as_success(self):
        a = {'initial': {k:'same' for k in ['student', 'adapter', 'teachers', 'torch_rng']}, 'batches': [], 'status':'error'}
        self.assertIn('未完整', probe.compare(a, a))


if __name__ == '__main__':
    unittest.main(verbosity=2)
