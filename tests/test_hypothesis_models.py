"""Colab smoke tests for ten independent PhaseBrain hypothesis references.
Run from the repository root after installing the project's PyTorch runtime:
    python -m unittest tests.test_hypothesis_models
"""
import unittest
import torch
from phasebrain_t4.architectures.runtime import MODELS, VOCAB_SIZE


class HypothesisModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261205)
        self.ids = torch.randint(0, VOCAB_SIZE, (2, 12))

    def test_mechanism_microcase_and_shared_weight_ablation(self):
        for key, cls in MODELS.items():
            with self.subTest(architecture=key):
                model = cls(VOCAB_SIZE, 32, 4, key, 64)
                full = model(self.ids)
                self.assertEqual(tuple(full.shape), (2, 12, VOCAB_SIZE))
                loss = full.float().square().mean() + model.auxiliary_loss()
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                baseline = model.ablate_mechanism(self.ids)
                self.assertEqual(tuple(baseline.shape), tuple(full.shape))
                self.assertTrue(torch.isfinite(baseline).all())
                self.assertGreater(float((full - baseline).abs().mean()), 1e-8)
                self.assertTrue(model.trace_state(), f"{key} exposed no mechanism trace")

    def test_future_token_intervention_preserves_prefix_logits(self):
        ids = self.ids[:1]
        changed = ids.clone()
        changed[:, -1] = (changed[:, -1] + 13) % VOCAB_SIZE
        for key, cls in MODELS.items():
            with self.subTest(architecture=key):
                model = cls(VOCAB_SIZE, 32, 4, key, 64).eval()
                with torch.inference_mode():
                    original = model(ids)
                    intervened = model(changed)
                self.assertLessEqual(float((original[:, :-1] - intervened[:, :-1]).abs().max()), 1e-5)
                self.assertGreater(float((original[:, -1] - intervened[:, -1]).abs().max()), 1e-8)

    def test_tlm_observer_is_frozen_after_explicit_freeze(self):
        model = MODELS["tlm"](VOCAB_SIZE, 32, 4, "tlm", 64)
        model.freeze_observer()
        self.assertTrue(all(not p.requires_grad for p in model.observer.parameters()))
        self.assertTrue(all(not p.requires_grad for p in model.r_error.parameters()))
        self.assertTrue(all(not p.requires_grad for p in model.r_direction.parameters()))

    def test_real_job_dimensions_and_tlm_inference(self):
        for key in ("tear", "cadenza", "tlm"):
            with self.subTest(architecture=key):
                model = MODELS[key](VOCAB_SIZE, 96, 4, key, 128).eval()
                with torch.inference_mode():
                    logits = model(self.ids)
                self.assertEqual(tuple(logits.shape), (2, 12, VOCAB_SIZE))
                self.assertTrue(torch.isfinite(logits).all())

    def test_tlm_phase_gradients_and_observer_freezing(self):
        model = MODELS["tlm"](VOCAB_SIZE, 32, 4, "tlm", 64)
        for p in model.associator.parameters():
            p.requires_grad_(False)
        model.training_phase = "E1"
        logits = model(self.ids)
        signals = model._tlm_aux
        target = torch.randint(0, VOCAB_SIZE, self.ids.shape)
        base_loss = torch.nn.functional.cross_entropy(signals["base_logits"].flatten(0, 1), target.flatten())
        direction_target = torch.autograd.grad(base_loss, signals["hidden"], retain_graph=True)[0].detach()
        loss = signals["error"].mean() + (signals["direction"] - direction_target).square().mean()
        loss.backward()
        for module in (model.observer, model.observer_readout, model.r_error, model.r_direction):
            self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters()))
        model.freeze_observer()
        for module in (model.observer, model.observer_readout, model.r_error, model.r_direction):
            self.assertTrue(all(not p.requires_grad for p in module.parameters()))
        for p in model.associator.parameters():
            p.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        model.training_phase = "E2"
        (model(self.ids).square().mean() + model._tlm_aux["error"].mean()).backward()
        self.assertIsNotNone(model.associator.token.weight.grad)
        self.assertTrue(all(p.grad is None for p in model.observer_readout.parameters()))


if __name__ == "__main__":
    unittest.main()
