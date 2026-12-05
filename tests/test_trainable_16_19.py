"""Smoke, gradient, and mechanism intervention checks for prototypes 16–19."""
import unittest
import torch
from phasebrain_t4.architectures import sutura16, escrow17, tensegridade18, contraponto19


class TrainableWaveTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.x = torch.tensor([[1, 4, 5, 6], [1, 8, 9, 0]])
        self.c = torch.tensor([[1, 5, 6, 0], [1, 2, 3, 0]])
        self.e = torch.tensor([[1, 7, 3, 0], [1, 8, 6, 0]])

    def test_shapes_gradients_and_ablation(self):
        for module in (sutura16, escrow17, tensegridade18, contraponto19):
            with self.subTest(module=module.__name__):
                model = module.Model(vocab_size=32, width=16, depth=3, max_seq=8)
                out = model(self.x, self.c, self.e)
                control = model(self.x, self.c, self.e, ablate=True)
                self.assertEqual(out['logits'].shape, (2, 4, 32))
                self.assertEqual(out['decision'].shape, (2, 3))
                self.assertTrue(torch.isfinite(out['logits']).all())
                self.assertFalse(torch.allclose(out['logits'], control['logits']))
                (out['logits'].square().mean() + out['decision'].square().mean()).backward()
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()))

    def test_escrow_absent_evidence_removes_funding(self):
        model = escrow17.Model(vocab_size=32, width=16, depth=3, max_seq=8)
        out = model(self.x, self.c, torch.zeros_like(self.e))
        self.assertEqual(out['trace']['budget'].sum().item(), 0)
        self.assertFalse(out['trace']['allowed'].any())

    def test_tension_suppression_stops_reopening(self):
        model = sutura16.Model(vocab_size=32, width=16, depth=3, max_seq=8)
        with torch.no_grad():
            model.tension.weight.zero_()
            model.tension.bias.fill_(10)
        self.assertTrue(model(self.x, self.c, self.e)['trace']['reopened'].any())
        with torch.no_grad():
            model.tension.bias.fill_(-10)
        self.assertFalse(model(self.x, self.c, self.e)['trace']['reopened'].any())

    def test_field_witness_change_alters_tension(self):
        model = tensegridade18.Model(vocab_size=32, width=16, depth=3, max_seq=8)
        with torch.no_grad():
            model.witness.weight.zero_()
            model.witness.bias.fill_(10)
        high = model(self.x, self.c, self.e)['trace']['tension']
        with torch.no_grad():
            model.witness.bias.fill_(-10)
        low = model(self.x, self.c, self.e)['trace']['tension']
        self.assertTrue(torch.all(high > low))

    def test_dissonance_changes_voice_mixture(self):
        model = contraponto19.Model(vocab_size=32, width=16, depth=3, max_seq=8)
        with torch.no_grad():
            model.detector.weight.zero_()
            model.detector.bias.fill_(10)
        high = model(self.x, self.c, self.e)
        with torch.no_grad():
            model.detector.bias.fill_(-10)
        low = model(self.x, self.c, self.e)
        self.assertTrue(torch.all(high['trace']['dissonance'] > low['trace']['dissonance']))
        self.assertFalse(torch.allclose(high['logits'], low['logits']))


if __name__ == '__main__':
    unittest.main()
