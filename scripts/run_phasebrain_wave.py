#!/usr/bin/env python3
"""Run explicit PhaseBrain draft jobs sequentially on a Colab NVIDIA T4.

The architecture owns checkpoint and resume semantics. This script supplies a
durable per-job output directory and calls the same ``run(job, output,
deadline)`` entrypoint used by the PhaseBrain executor.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from typing import Any, Iterable
import zipfile


COMPLETE_EVALUATION_FIELDS = (
    "evaluation_complete",
    "probes_complete",
    "trace_complete",
)
DEFAULT_WALL_BUDGET_SECONDS = 5 * 60 * 60
DEFAULT_FINALIZE_RESERVE_SECONDS = 15 * 60
PINNED_SOURCE_BRANCH = "pilotos-t4-dez05"
PINNED_SOURCE_COMMIT = "5ae5d01e38ce84e327fe1bada623c0c820be18d8"
ARCH_ID_RE = re.compile(r"[a-z][a-z0-9_]*\Z")
SAFE_WAVE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, value: Any) -> None:
    """Write JSON durably without leaving a partial receipt on interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass


def _canonical_sha256(value: Any) -> str:
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_draft_jobs(draft_paths: Iterable[Path]) -> list[dict[str, Any]]:
    """Load one or more standard ``{"jobs": [...]}`` drafts in input order."""
    jobs: list[dict[str, Any]] = []
    seen: set[str] = set()
    paths = list(draft_paths)
    if not paths:
        raise ValueError("provide at least one draft JSON file")
    for draft_path in paths:
        draft_path = Path(draft_path)
        try:
            draft = json.loads(draft_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read draft {draft_path}: {exc}") from exc
        if not isinstance(draft, dict) or not isinstance(draft.get("jobs"), list):
            raise ValueError(f"draft {draft_path} must have the standard {{'jobs': [...]}} shape")
        for index, job in enumerate(draft["jobs"]):
            if not isinstance(job, dict):
                raise ValueError(f"draft {draft_path} job {index} must be an object")
            job_id = job.get("id")
            if not isinstance(job_id, str) or not ARCH_ID_RE.fullmatch(job_id):
                raise ValueError(f"draft {draft_path} job {index} has an invalid architecture id")
            if job_id in seen:
                raise ValueError(f"duplicate job id {job_id!r} across supplied drafts")
            seen.add(job_id)
            jobs.append({"job": job, "draft": str(draft_path)})
    if not jobs:
        raise ValueError("the supplied drafts contain no jobs")
    return jobs


def select_jobs(jobs: list[dict[str, Any]], selected_ids: Iterable[str] | None) -> list[dict[str, Any]]:
    selected = list(selected_ids or [])
    if not selected:
        return jobs
    if len(selected) != len(set(selected)):
        raise ValueError("job selection contains duplicate ids")
    by_id = {record["job"]["id"]: record for record in jobs}
    missing = [job_id for job_id in selected if job_id not in by_id]
    if missing:
        raise ValueError(f"selected job id(s) not found in drafts: {', '.join(missing)}")
    return [by_id[job_id] for job_id in selected]


def evaluation_status(result: dict[str, Any]) -> str:
    """Classify full evaluation independently from training-pilot completion."""
    reported = "questions_total" in result or any(key in result for key in COMPLETE_EVALUATION_FIELDS)
    complete = (
        result.get("status") == "ok"
        and result.get("questions_total") == 1000
        and all(result.get(key) is True for key in COMPLETE_EVALUATION_FIELDS)
    )
    if complete:
        return "complete"
    return "partial" if reported else "not_reported"


def pilot_status(result: dict[str, Any]) -> str:
    """A finished pilot does not imply its 1,000-question evaluation is done."""
    if result.get("pilot_complete") is True or result.get("status") == "ok":
        return "completed"
    if result.get("status") == "partial":
        return "partial"
    return "failed"


def _require_t4() -> dict[str, Any]:
    """Require the active device to be an NVIDIA T4 (compute capability 7.5)."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch with CUDA is required; CPU execution is not allowed") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; PhaseBrain wave pilots require an NVIDIA T4")
    device_index = torch.cuda.current_device()
    device_name = torch.cuda.get_device_name(device_index)
    capability = tuple(torch.cuda.get_device_capability(device_index))
    if capability != (7, 5) or "t4" not in device_name.lower():
        raise RuntimeError(
            f"active GPU must be an NVIDIA T4 with sm_75; got {device_name!r}, capability {capability}"
        )
    return {
        "device_index": device_index,
        "device_name": device_name,
        "compute_capability": f"sm_{capability[0]}{capability[1]}",
        "torch_version": getattr(torch, "__version__", "unknown"),
        "cuda_runtime_version": getattr(getattr(torch, "version", None), "cuda", None),
    }


def _job_finalize_reserve(job: dict[str, Any]) -> float:
    value = job.get("finalize_reserve_seconds", 0)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
        raise ValueError(f"job {job.get('id')!r} has an invalid finalize_reserve_seconds")
    return float(value)


def copy_verified_zip(source: Path, drive_root: Path) -> dict[str, Any]:
    """Copy a ZIP to Drive atomically and verify its bytes and ZIP structure."""
    source = Path(source).expanduser().resolve()
    drive_root = Path(drive_root).expanduser().resolve()
    def valid_zip(path: Path) -> bool:
        if not zipfile.is_zipfile(path):
            return False
        try:
            with zipfile.ZipFile(path) as archive:
                return archive.testzip() is None
        except (OSError, zipfile.BadZipFile):
            return False

    if not source.is_file() or not valid_zip(source):
        raise ValueError(f"bundle is not a readable ZIP file: {source}")
    if not drive_root.is_dir():
        raise ValueError(f"Drive root must already be mounted and be a directory: {drive_root}")
    destination_dir = drive_root / "bundles"
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / source.name

    def digest(path: Path) -> str:
        checksum = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                checksum.update(chunk)
        return checksum.hexdigest()

    source_hash = digest(source)
    if source.resolve() == destination.resolve():
        copied = False
    else:
        fd, temporary_name = tempfile.mkstemp(prefix=f".{source.name}.", suffix=".tmp", dir=destination_dir)
        os.close(fd)
        temporary = Path(temporary_name)
        try:
            shutil.copyfile(source, temporary)
            if temporary.stat().st_size != source.stat().st_size or digest(temporary) != source_hash:
                raise IOError("copied ZIP failed byte-for-byte SHA-256 verification")
            if not valid_zip(temporary):
                raise IOError("copied ZIP failed archive integrity verification")
            os.replace(temporary, destination)
            copied = True
        finally:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
    if not destination.is_file() or digest(destination) != source_hash or not valid_zip(destination):
        raise IOError("Drive ZIP copy did not pass final verification")
    return {
        "source": str(source),
        "drive_copy": str(destination),
        "bytes": destination.stat().st_size,
        "sha256": source_hash,
        "verified": True,
        "copied": copied,
    }


def _read_previous_receipt(path: Path, job_hash: str, source_commit: str) -> dict[str, Any] | None:
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(receipt, dict):
        return None
    if (receipt.get("job_sha256") != job_hash or receipt.get("source_commit") != source_commit
            or receipt.get("pilot_status") != "completed"):
        return None
    result = receipt.get("result")
    if isinstance(result, dict) and isinstance(result.get("checkpoint_path"), str):
        checkpoint = Path(result["checkpoint_path"])
        if not checkpoint.is_absolute():
            checkpoint = Path(receipt.get("output_dir", path.parent)) / checkpoint
        if not checkpoint.exists():
            return None
    return receipt


def _aggregate_evaluation_status(receipts: list[dict[str, Any]], total: int) -> str:
    if total > 0 and sum(item.get("evaluation_status") == "complete" for item in receipts) == total:
        return "complete"
    if any(item.get("evaluation_status") in ("partial", "complete") for item in receipts):
        return "partial"
    return "not_reported"


def run_wave(
    *,
    draft_paths: Iterable[Path],
    drive_root: Path,
    wave_id: str,
    budget_seconds: float = DEFAULT_WALL_BUDGET_SECONDS,
    finalize_reserve_seconds: float = DEFAULT_FINALIZE_RESERVE_SECONDS,
    job_budget_seconds: float | None = None,
    selected_ids: Iterable[str] | None = None,
    bundle_zip: Path | None = None,
    resume_completed: bool = True,
    source_branch: str = PINNED_SOURCE_BRANCH,
    source_commit: str = PINNED_SOURCE_COMMIT,
) -> dict[str, Any]:
    """Execute selected draft jobs sequentially and checkpoint receipts to Drive.

    The model's ``run`` function owns its checkpoints. Each invocation receives
    its own monotonic deadline; when no per-job budget is set, remaining work
    time is divided evenly among jobs that have not completed yet.
    """
    if not SAFE_WAVE_ID_RE.fullmatch(wave_id):
        raise ValueError("wave_id may contain only letters, digits, dot, underscore, and hyphen")
    if (not math.isfinite(budget_seconds) or not math.isfinite(finalize_reserve_seconds)
            or budget_seconds <= 0 or finalize_reserve_seconds < 0 or finalize_reserve_seconds >= budget_seconds):
        raise ValueError("budget must be positive and greater than the non-negative finalization reserve")
    if job_budget_seconds is not None and (not math.isfinite(job_budget_seconds) or job_budget_seconds <= 0):
        raise ValueError("job_budget_seconds must be positive")
    if not isinstance(source_commit, str) or not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("source_commit must be a full 40-character lowercase Git SHA")
    drive_root = Path(drive_root).expanduser().resolve()
    if not drive_root.is_dir():
        raise ValueError(f"Drive root must already be mounted and be a directory: {drive_root}")

    draft_paths = list(draft_paths)
    records = select_jobs(load_draft_jobs(draft_paths), selected_ids)
    for record in records:
        reserve = _job_finalize_reserve(record["job"])
        if job_budget_seconds is not None and job_budget_seconds <= reserve:
            raise ValueError(f"job budget must exceed {record['job']['id']!r}'s finalize reserve of {reserve:g}s")
    hardware = _require_t4()
    wave_dir = drive_root / "pilots" / wave_id
    wave_dir.mkdir(parents=True, exist_ok=True)
    start_monotonic = time.monotonic()
    work_deadline = start_monotonic + budget_seconds - finalize_reserve_seconds
    run_receipts: list[dict[str, Any]] = []
    zip_receipt = copy_verified_zip(bundle_zip, drive_root) if bundle_zip is not None else None
    manifest_path = wave_dir / "wave_receipt.json"
    started_at = _utc_now()

    def persist_wave(pilot_state: str, stop_reason: str | None = None) -> None:
        completed = sum(item.get("pilot_status") == "completed" for item in run_receipts)
        _atomic_write_json(manifest_path, {
            "schema_version": 1,
            "wave_id": wave_id,
            "pilot_status": pilot_state,
            "evaluation_status": _aggregate_evaluation_status(run_receipts, len(records)),
            "started_at_utc": started_at,
            "updated_at_utc": _utc_now(),
            "configured_wall_budget_seconds": budget_seconds,
            "configured_finalize_reserve_seconds": finalize_reserve_seconds,
            "configured_job_budget_seconds": job_budget_seconds,
            "source_branch": source_branch,
            "source_commit": source_commit,
            "hardware": hardware,
            "drafts": [str(Path(path).expanduser().resolve()) for path in draft_paths],
            "selected_job_ids": [item["job"]["id"] for item in records],
            "stop_reason": stop_reason,
            "bundle_zip": zip_receipt,
            "jobs": run_receipts,
            "pilot_jobs_completed": completed,
            "pilot_jobs_total": len(records),
            "evaluations_completed": sum(item.get("evaluation_status") == "complete" for item in run_receipts),
        })

    persist_wave("running")
    stop_reason: str | None = None
    previous_receipts: dict[str, dict[str, Any]] = {}
    if resume_completed:
        for record in records:
            job = record["job"]
            receipt_path = wave_dir / "jobs" / job["id"] / "pilot_receipt.json"
            previous = _read_previous_receipt(receipt_path, _canonical_sha256(job), source_commit)
            if previous is not None:
                previous_receipts[job["id"]] = previous

    for index, record in enumerate(records):
        job = record["job"]
        job_id = job["id"]
        job_dir = wave_dir / "jobs" / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        receipt_path = job_dir / "pilot_receipt.json"
        job_hash = _canonical_sha256(job)
        previous = previous_receipts.get(job_id)
        if previous is not None:
            run_receipts.append({**previous, "execution_state": "skipped_completed_receipt"})
            persist_wave("running")
            continue

        now = time.monotonic()
        remaining = work_deadline - now
        if remaining <= 0:
            stop_reason = "pilot_budget_exhausted_before_next_job"
            for pending in records[index:]:
                pending_job = pending["job"]
                saved = previous_receipts.get(pending_job["id"])
                if saved is not None:
                    run_receipts.append({**saved, "execution_state": "skipped_completed_receipt"})
                    continue
                pending_dir = wave_dir / "jobs" / pending_job["id"]
                pending_receipt = {
                    "schema_version": 1,
                    "wave_id": wave_id,
                    "job_id": pending_job["id"],
                    "job_sha256": _canonical_sha256(pending_job),
                    "draft": pending["draft"],
                    "execution_state": "not_started_budget_exhausted",
                    "source_branch": source_branch,
                    "source_commit": source_commit,
                    "run_status": "not_started",
                    "pilot_status": "partial",
                    "evaluation_status": "not_reported",
                    "reason": stop_reason,
                    "recorded_at_utc": _utc_now(),
                }
                _atomic_write_json(pending_dir / "pilot_receipt.json", pending_receipt)
                run_receipts.append(pending_receipt)
            persist_wave("partial", stop_reason)
            break

        pending = [item for item in records[index:] if item["job"]["id"] not in previous_receipts]
        internal_reserve = sum(_job_finalize_reserve(item["job"]) for item in pending)
        active_budget = remaining - internal_reserve
        if active_budget <= 0:
            stop_reason = "insufficient_time_after_model_finalize_reserves"
            for pending_record in pending:
                pending_job = pending_record["job"]
                pending_dir = wave_dir / "jobs" / pending_job["id"]
                pending_receipt = {
                    "schema_version": 1,
                    "wave_id": wave_id,
                    "job_id": pending_job["id"],
                    "job_sha256": _canonical_sha256(pending_job),
                    "draft": pending_record["draft"],
                    "execution_state": "not_started_insufficient_work_time",
                    "source_branch": source_branch,
                    "source_commit": source_commit,
                    "run_status": "not_started",
                    "pilot_status": "partial",
                    "evaluation_status": "not_reported",
                    "reason": stop_reason,
                    "recorded_at_utc": _utc_now(),
                }
                _atomic_write_json(pending_dir / "pilot_receipt.json", pending_receipt)
                run_receipts.append(pending_receipt)
            persist_wave("partial", stop_reason)
            break
        reserve = _job_finalize_reserve(job)
        assigned = reserve + active_budget / len(pending)
        if job_budget_seconds is not None:
            assigned = min(assigned, job_budget_seconds)
        deadline = min(work_deadline, now + assigned)
        job_started_at = _utc_now()
        started = time.monotonic()
        receipt: dict[str, Any] = {
            "schema_version": 1,
            "wave_id": wave_id,
            "job_id": job_id,
            "job_sha256": job_hash,
            "draft": record["draft"],
            "output_dir": str(job_dir),
            "execution_state": "running",
            "source_branch": source_branch,
            "source_commit": source_commit,
            "run_status": "running",
            "pilot_status": "partial",
            "evaluation_status": "not_reported",
            "started_at_utc": job_started_at,
            "configured_job_budget_seconds": assigned,
        }
        _atomic_write_json(receipt_path, receipt)
        run_receipts.append(receipt)
        persist_wave("running")
        try:
            module = importlib.import_module(f"phasebrain_t4.architectures.{job_id}")
            result = module.run(job=job, output=job_dir, deadline=deadline)
            if not isinstance(result, dict):
                raise TypeError(f"{job_id}.run must return a dictionary, got {type(result).__name__}")
            # Fail this job's receipt rather than emitting a truncated, unusable result.
            json.dumps(result, ensure_ascii=False)
            receipt.update({
                "run_status": result.get("status", "unspecified"),
                "pilot_status": pilot_status(result),
                "evaluation_status": evaluation_status(result),
                "result": result,
            })
        except Exception as exc:  # preserve this job's failure and continue with later jobs
            receipt.update({
                "run_status": "error",
                "pilot_status": "failed",
                "evaluation_status": "not_reported",
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
        receipt["elapsed_seconds"] = max(0.0, time.monotonic() - started)
        receipt["deadline_overrun_seconds"] = max(0.0, time.monotonic() - deadline)
        receipt["execution_state"] = "finished"
        receipt["finished_at_utc"] = _utc_now()
        _atomic_write_json(receipt_path, receipt)
        persist_wave("running")

        # Executor deadlines are cooperative. If a model returns late, preserve
        # its receipt and do not start another job after the work deadline.
        if time.monotonic() >= work_deadline and index + 1 < len(records):
            stop_reason = "pilot_budget_exhausted_after_job"
            for pending in records[index + 1:]:
                pending_job = pending["job"]
                saved = previous_receipts.get(pending_job["id"])
                if saved is not None:
                    run_receipts.append({**saved, "execution_state": "skipped_completed_receipt"})
                    continue
                pending_dir = wave_dir / "jobs" / pending_job["id"]
                pending_receipt = {
                    "schema_version": 1,
                    "wave_id": wave_id,
                    "job_id": pending_job["id"],
                    "job_sha256": _canonical_sha256(pending_job),
                    "draft": pending["draft"],
                    "execution_state": "not_started_budget_exhausted",
                    "source_branch": source_branch,
                    "source_commit": source_commit,
                    "run_status": "not_started",
                    "pilot_status": "partial",
                    "evaluation_status": "not_reported",
                    "reason": stop_reason,
                    "recorded_at_utc": _utc_now(),
                }
                _atomic_write_json(pending_dir / "pilot_receipt.json", pending_receipt)
                run_receipts.append(pending_receipt)
            persist_wave("partial", stop_reason)
            break

    finalization_started = time.monotonic()
    completed_count = sum(item.get("pilot_status") == "completed" for item in run_receipts)
    evaluation_count = sum(item.get("evaluation_status") == "complete" for item in run_receipts)
    if stop_reason is None and len(run_receipts) == len(records):
        state = "completed" if completed_count == len(records) else "partial"
    else:
        state = "partial"
    persist_wave(state, stop_reason)
    # Final elapsed is a measured duration, and is distinct from the configured
    # reserve. Include the first final receipt write in that measured duration.
    finalization_elapsed = max(0.0, time.monotonic() - finalization_started)
    final_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    final_manifest.update({
        "finished_at_utc": _utc_now(),
        "elapsed_seconds": max(0.0, time.monotonic() - start_monotonic),
        "finalization_elapsed_seconds": finalization_elapsed,
        "pilot_jobs_completed": completed_count,
        "evaluations_completed": evaluation_count,
        "pilot_jobs_total": len(records),
        "pilot_status": state,
        "evaluation_status": _aggregate_evaluation_status(run_receipts, len(records)),
    })
    _atomic_write_json(manifest_path, final_manifest)
    return final_manifest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", action="append", required=True, type=Path,
                        help="standard draft JSON with a top-level jobs array; may be repeated")
    parser.add_argument("--drive-root", required=True, type=Path,
                        help="existing mounted Drive directory, for example /content/drive/MyDrive/PhaseBrain")
    parser.add_argument("--wave-id", default=None,
                        help="stable output folder name; defaults to the current UTC timestamp")
    parser.add_argument("--job-id", action="append", default=None,
                        help="run only this architecture id; repeat to select several")
    parser.add_argument("--budget-seconds", type=float, default=DEFAULT_WALL_BUDGET_SECONDS,
                        help="total wall-clock budget (default: five hours)")
    parser.add_argument("--finalize-reserve-seconds", type=float, default=DEFAULT_FINALIZE_RESERVE_SECONDS,
                        help="configured time kept for final receipts and Drive I/O (default: 900 seconds)")
    parser.add_argument("--job-budget-seconds", type=float, default=None,
                        help="optional per-job cap; otherwise remaining pilot time is shared sequentially")
    parser.add_argument("--bundle-zip", type=Path, default=None,
                        help="optional source ZIP to copy to Drive and verify by SHA-256")
    parser.add_argument("--source-branch", default=PINNED_SOURCE_BRANCH,
                        help="source branch recorded in receipts (default: pinned Colab branch)")
    parser.add_argument("--source-commit", default=PINNED_SOURCE_COMMIT,
                        help="full source Git SHA recorded in receipts (default: pinned Colab commit)")
    parser.add_argument("--rerun-completed", action="store_true",
                        help="rerun matching pilot-complete receipts in this wave directory")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    wave_id = args.wave_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    # Running from wave/scripts still imports the checkout's core package.
    checkout_root = Path(__file__).resolve().parents[2]
    if str(checkout_root) not in sys.path:
        sys.path.insert(0, str(checkout_root))
    try:
        manifest = run_wave(
            draft_paths=args.draft,
            drive_root=args.drive_root,
            wave_id=wave_id,
            budget_seconds=args.budget_seconds,
            finalize_reserve_seconds=args.finalize_reserve_seconds,
            job_budget_seconds=args.job_budget_seconds,
            selected_ids=args.job_id,
            bundle_zip=args.bundle_zip,
            resume_completed=not args.rerun_completed,
            source_branch=args.source_branch,
            source_commit=args.source_commit,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0 if manifest.get("pilot_status") == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
