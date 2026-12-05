"""Focused contract tests for the durable PhaseBrain pilot wave runner."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_phasebrain_wave.py"
SPEC = importlib.util.spec_from_file_location("run_phasebrain_wave", SCRIPT)
wave = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(wave)


class PhaseBrainWaveTests(unittest.TestCase):
    def test_pilot_completion_and_evaluation_completion_are_separate(self):
        pilot_only = {
            "status": "partial",
            "pilot_complete": True,
            "questions_total": 1000,
            "evaluation_complete": True,
            "probes_complete": False,
            "trace_complete": True,
        }
        self.assertEqual(wave.pilot_status(pilot_only), "completed")
        self.assertEqual(wave.evaluation_status(pilot_only), "partial")
        self.assertEqual(wave.evaluation_status({"status": "partial", "pilot_complete": True}), "not_reported")

    def test_full_evaluation_requires_exact_question_count_and_all_completion_flags(self):
        complete = {
            "status": "ok",
            "questions_total": 1000,
            "evaluation_complete": True,
            "probes_complete": True,
            "trace_complete": True,
        }
        self.assertEqual(wave.evaluation_status(complete), "complete")
        self.assertEqual(wave.evaluation_status({**complete, "status": "partial"}), "partial")
        for field in wave.COMPLETE_EVALUATION_FIELDS:
            incomplete = {**complete, field: False}
            self.assertEqual(wave.evaluation_status(incomplete), "partial")
        self.assertEqual(wave.evaluation_status({**complete, "questions_total": 999}), "partial")

    def test_multiple_drafts_selection_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first.json"
            second = Path(tmp) / "second.json"
            first.write_text(json.dumps({"jobs": [{"id": "tear", "steps": 3}]}), encoding="utf-8")
            second.write_text(json.dumps({"jobs": [{"id": "notario", "data": "fixture"}]}), encoding="utf-8")
            jobs = wave.load_draft_jobs([first, second])
            selected = wave.select_jobs(jobs, ["notario"])
            self.assertEqual([item["job"]["id"] for item in selected], ["notario"])
            second.write_text(json.dumps({"jobs": [{"id": "tear"}]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate job id"):
                wave.load_draft_jobs([first, second])

    def test_runs_sequentially_with_exact_run_contract_and_persists_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            drive.mkdir()
            draft = root / "draft.json"
            jobs = [{"id": "tear", "steps": 7}, {"id": "notario", "data": {"split": "pilot"}}]
            draft.write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
            calls = []

            def run(**kwargs):
                calls.append(kwargs)
                if kwargs["job"]["id"] == "tear":
                    return {"status": "partial", "pilot_complete": True}
                return {
                    "status": "ok",
                    "questions_total": 1000,
                    "evaluation_complete": True,
                    "probes_complete": True,
                    "trace_complete": True,
                }

            def module_for(name):
                return SimpleNamespace(run=run)

            with patch.object(wave, "_require_t4", return_value={"device_name": "Tesla T4", "compute_capability": "sm_75"}), \
                    patch.object(wave.importlib, "import_module", side_effect=module_for):
                manifest = wave.run_wave(
                    draft_paths=[draft],
                    drive_root=drive,
                    wave_id="focused-test",
                    budget_seconds=30,
                    finalize_reserve_seconds=2,
                    job_budget_seconds=10,
                )

            self.assertEqual([call["job"]["id"] for call in calls], ["tear", "notario"])
            self.assertTrue(all(set(call) == {"job", "output", "deadline"} for call in calls))
            self.assertTrue(all(isinstance(call["deadline"], float) for call in calls))
            self.assertTrue(all(call["output"].is_dir() for call in calls))
            self.assertEqual(manifest["pilot_status"], "completed")
            self.assertEqual(manifest["evaluation_status"], "partial")
            self.assertEqual(manifest["pilot_jobs_completed"], 2)
            self.assertEqual(manifest["evaluations_completed"], 1)
            self.assertEqual(manifest["source_commit"], wave.PINNED_SOURCE_COMMIT)
            tear_receipt = json.loads((drive / "pilots/focused-test/jobs/tear/pilot_receipt.json").read_text())
            notario_receipt = json.loads((drive / "pilots/focused-test/jobs/notario/pilot_receipt.json").read_text())
            self.assertEqual(tear_receipt["pilot_status"], "completed")
            self.assertEqual(tear_receipt["evaluation_status"], "not_reported")
            self.assertEqual(notario_receipt["evaluation_status"], "complete")

            # A matching finished pilot receipt makes a rerun idempotent.
            with patch.object(wave, "_require_t4", return_value={"device_name": "Tesla T4", "compute_capability": "sm_75"}), \
                    patch.object(wave.importlib, "import_module", side_effect=AssertionError("completed job was rerun")):
                resumed = wave.run_wave(
                    draft_paths=[draft],
                    drive_root=drive,
                    wave_id="focused-test",
                    budget_seconds=30,
                    finalize_reserve_seconds=2,
                )
            self.assertEqual(resumed["pilot_jobs_completed"], 2)
            self.assertTrue(all(item["execution_state"] == "skipped_completed_receipt" for item in resumed["jobs"]))

    def test_job_finalize_reserve_is_included_in_auto_deadline_allocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            drive.mkdir()
            draft = root / "draft.json"
            draft.write_text(json.dumps({"jobs": [
                {"id": "cce", "finalize_reserve_seconds": 9},
                {"id": "cf", "finalize_reserve_seconds": 9},
            ]}), encoding="utf-8")
            calls = []

            def run(**kwargs):
                calls.append(kwargs)
                return {"status": "partial", "pilot_complete": True}

            with patch.object(wave, "_require_t4", return_value={"device_name": "Tesla T4", "compute_capability": "sm_75"}), \
                    patch.object(wave.importlib, "import_module", return_value=SimpleNamespace(run=run)):
                manifest = wave.run_wave(
                    draft_paths=[draft], drive_root=drive, wave_id="reserved-test",
                    budget_seconds=40, finalize_reserve_seconds=2,
                )
            self.assertEqual(len(calls), 2)
            self.assertTrue(all(item["configured_job_budget_seconds"] > 9 for item in manifest["jobs"]))
            self.assertEqual(manifest["pilot_status"], "completed")
            self.assertEqual(manifest["evaluation_status"], "not_reported")

    def test_rejects_nonfinite_budgets_and_caps_that_consume_job_reserve(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            drive.mkdir()
            draft = root / "draft.json"
            draft.write_text(json.dumps({"jobs": [{"id": "cce", "finalize_reserve_seconds": 9}]}), encoding="utf-8")
            with patch.object(wave, "_require_t4", side_effect=AssertionError("validation should happen first")):
                for kwargs in (
                    {"budget_seconds": float("nan")},
                    {"finalize_reserve_seconds": float("inf")},
                    {"job_budget_seconds": 9},
                ):
                    with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                        arguments = {"budget_seconds": 40, "finalize_reserve_seconds": 2, **kwargs}
                        wave.run_wave(draft_paths=[draft], drive_root=drive, wave_id="invalid-budget", **arguments)

    def test_drive_zip_copy_is_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            drive.mkdir()
            bundle = root / "bundle.zip"
            with zipfile.ZipFile(bundle, "w") as archive:
                archive.writestr("draft.json", '{"jobs": []}')
            receipt = wave.copy_verified_zip(bundle, drive)
            copied = drive / "bundles" / "bundle.zip"
            self.assertTrue(receipt["verified"])
            self.assertTrue(zipfile.is_zipfile(copied))
            self.assertEqual(hashlib.sha256(bundle.read_bytes()).hexdigest(), receipt["sha256"])

    def test_t4_guard_rejects_other_capabilities(self):
        fake_torch = SimpleNamespace(
            __version__="test",
            version=SimpleNamespace(cuda="test-cuda"),
            cuda=SimpleNamespace(
                is_available=lambda: True,
                current_device=lambda: 0,
                get_device_name=lambda _index: "NVIDIA A100",
                get_device_capability=lambda _index: (8, 0),
            ),
        )
        with patch.dict("sys.modules", {"torch": fake_torch}):
            with self.assertRaisesRegex(RuntimeError, "must be an NVIDIA T4"):
                wave._require_t4()


if __name__ == "__main__":
    unittest.main()
