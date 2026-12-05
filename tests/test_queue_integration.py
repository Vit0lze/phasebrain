import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from phasebrain_t4.architectures import cantus_cadencia, commitment_models, runtime


ROOT = Path(__file__).resolve().parents[1]
STAGE_1 = json.loads((ROOT / "queue_draft.json").read_text())["jobs"]
STAGE_2 = json.loads((ROOT / "queue_draft_etapa_0002.json").read_text())["jobs"]
CANTUS = json.loads((ROOT / "cantus_job.json").read_text())


class QueueIntegrationTests(unittest.TestCase):
    def test_runner_contract_and_t4_only(self):
        jobs = [*STAGE_1, *STAGE_2, CANTUS]
        self.assertEqual(len({job["id"] for job in jobs}), 15)
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "get_device_name", return_value="NVIDIA A100"):
            for job in jobs:
                with self.subTest(job=job["id"]):
                    runner = importlib.import_module(f'phasebrain_t4.architectures.{job["id"]}')
                    with self.assertRaisesRegex(RuntimeError, "NVIDIA T4"):
                        runner.run(job=job, output=Path(directory) / job["id"], deadline=0)

    def check_backward(self, model, loss):
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(bool(torch.isfinite(grad).all()) for grad in gradients))
        self.assertTrue(any(bool(grad.count_nonzero()) for grad in gradients))

    def test_backward_at_draft_dimensions(self):
        torch.manual_seed(41)
        for job in STAGE_1:
            name = job["id"]
            with self.subTest(job=name):
                config = job["arch"]
                model = runtime.MODELS[name](runtime.VOCAB_SIZE, config["width"],
                                             config["depth"], name, config["max_seq"])
                ids = torch.randint(0, runtime.VOCAB_SIZE, (1, job["seq_len"]))
                logits = model(ids)
                self.assertEqual(logits.shape, (1, job["seq_len"], runtime.VOCAB_SIZE))
                self.check_backward(model, logits.float().square().mean() + model.auxiliary_loss())
        for job in STAGE_2:
            name = job["id"]
            with self.subTest(job=name):
                model = commitment_models.MODELS[name](job["width"])
                ids = torch.tensor([commitment_models.encode("a question")])
                proposal = torch.tensor([commitment_models.encode("the proposed claim")])
                challenge = torch.tensor([commitment_models.encode("a competing claim")])
                out = model(ids, proposal, challenge)
                self.assertEqual(out["logits"].shape, (1, commitment_models.MAX_LEN, commitment_models.VOCAB))
                self.check_backward(model, out["logits"].float().square().mean() + out["aux"])
        with self.subTest(job=CANTUS["id"]):
            model = cantus_cadencia.CantusModel(CANTUS["width"], CANTUS["depth"])
            ids = torch.tensor([cantus_cadencia.encode("a question")])
            proposal = torch.tensor([cantus_cadencia.encode("the proposed claim")])
            challenge = torch.tensor([cantus_cadencia.encode("a competing claim")])
            out = model.forward_cadence(ids, proposal, challenge)
            loss = cantus_cadencia.cadence_loss(out, proposal, challenge, torch.tensor([0]), torch.tensor([0]))
            self.check_backward(model, loss)
