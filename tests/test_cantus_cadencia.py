import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import torch

MODULE = Path(__file__).resolve().parents[1] / 'phasebrain_t4/architectures/cantus_cadencia.py'
spec = importlib.util.spec_from_file_location('cantus_cadencia', MODULE)
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


class CantusTests(unittest.TestCase):
    def test_forward_backward_typed_slots_and_cpu_autocast(self):
        torch.manual_seed(1)
        m = c.CantusModel(width=8, depth=1, slots=16, max_cadence=16)
        x = torch.tensor([c.encode('context', 16), c.encode('question', 16)])
        target = torch.tensor([c.encode('answer', 16), c.encode('wrong', 16)])
        self.assertEqual(m.encode_context(x)[1].shape, (2, 16, 8))
        self.assertEqual(m.slot_type_ids.tolist(), [i % 5 for i in range(16)])
        with torch.autocast('cpu', dtype=torch.bfloat16):
            out = m.forward_cadence(x, target, target)
            loss = c.cadence_loss(out, target, target, torch.tensor([0, 2]), torch.tensor([0, 1]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(m.interval[-1].weight.grad.abs().sum().item(), 0)
        self.assertGreater(m.slot_type.weight.grad.abs().sum().item(), 0)

    def test_motive_checkpoint_resume_and_gate(self):
        torch.manual_seed(3)
        m = c.CantusModel(width=8, depth=1, max_cadence=16)
        m.consolidate_motive(1, torch.randn(8), torch.randn(8))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'ckpt.pt'
            torch.save(m.state_dict(), path)
            restored = c.CantusModel(width=8, depth=1, max_cadence=16)
            restored.load_state_dict(torch.load(path, weights_only=True))
            self.assertTrue(torch.equal(restored.motive_values, m.motive_values))
            x = torch.tensor([c.encode('answer', 16)])
            self.assertIsNotNone(restored.forward_cadence(x, x, x)['motive_similarity'])
        self.assertTrue(m.gate_cadence('claim', 0, .1)['assertive'])
        self.assertFalse(m.gate_cadence('claim', 0, .9)['assertive'])
        self.assertFalse(m.gate_cadence('claim', 1, .1)['assertive'])

    def test_ledger_reconciles_uncommitted_tail(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'ledger.jsonl'
            p.write_text(''.join(json.dumps({'step': n}) + '\n' for n in (1, 2, 3)) + '{broken', encoding='utf8')
            c._reconcile_ledger(p, 2)
            self.assertEqual([json.loads(x)['step'] for x in p.read_text().splitlines()], [1, 2])
            with self.assertRaises(ValueError):
                c._reconcile_ledger(p, 3)
            c._reconcile_ledger(p, 0)
            self.assertEqual(p.read_text(), '')

if __name__ == '__main__':
    unittest.main()
