"""Run the PhaseBrain campaign by stage from a single Colab entrypoint."""
import csv
import importlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time
import zipfile

from phasebrain_t4.workflow import DATASET_REVISION, corpus as train_corpus, file_sha, publish_json
from phasebrain_t4.pilot import preflight

REPO = Path(__file__).resolve().parents[1]
EVIDENCE_STAGES = {
    4: ("sutura16", "escrow17", "tensegridade18", "contraponto19"),
    5: ("mcl20_train", "fiador21_train", "ratio22_train"),
    6: ("cantus23_train", "hypotheca24", "lastro25"),
}
RESERVE = 900


def _read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _stages():
    return {
        1: ("Primeiros dez pilotos", _read(REPO / "queue_draft.json")["jobs"]),
        2: ("Compromissos e cauções", _read(REPO / "queue_draft_etapa_0002.json")["jobs"]),
        3: ("CANTUS Cadência", [_read(REPO / "cantus_job.json")]),
        **{number: (f"Hipóteses novas · lote {number - 3}",
                    [{"id": job_id, "steps": 512} for job_id in ids])
           for number, ids in EVIDENCE_STAGES.items()},
    }


def catalog():
    return [{"number": number, "label": title, "jobs": [job["id"] for job in jobs]}
            for number, (title, jobs) in _stages().items()]


def _stage_path(drive, number):
    return Path(drive) / f"etapa_{number:04d}"


def _job_status(directory, stage, job):
    output = directory / job["id"]
    checked = output / "latest.pt"
    pilot = _read(output / "pilot_receipt.json")
    ev = _read(output / "campaign_evaluation.json")
    return {
        "id": job["id"],
        "trained": pilot.get("pilot_complete") is True and checked.is_file(),
        "checkpoint": checked.is_file(),
        "questions": ev.get("questions_total", 0),
        "evaluated": ev.get("evaluation_complete") is True and ev.get("questions_total") == 1000,
        "fully_complete": ev.get("status") == "ok" and ev.get("questions_total") == 1000
                          and all(ev.get(flag) is True for flag in
                                  ("evaluation_complete", "probes_complete", "trace_complete")),
        "seconds_last_training_call": pilot.get("seconds_elapsed"),
        "error": ev.get("error") or pilot.get("error"),
    }


def status(drive, stages):
    known = _stages()
    report = []
    for number in stages:
        label, jobs = known[number]
        folder = _stage_path(drive, number)
        rows = [_job_status(folder, number, job) for job in jobs]
        report.append({"number": number, "label": label, "total": len(rows),
                       "trained": sum(row["trained"] for row in rows),
                       "evaluated": sum(row["evaluated"] for row in rows),
                       "fully_complete": sum(row["fully_complete"] for row in rows),
                       "jobs": rows})
    return report


def _heldout(path, train_path, deadline):
    """Materialize deterministic GSM8K test split and verify no duplicated prompts."""
    source = path.with_suffix(".provenance.json")
    if path.exists() and source.exists():
        proof = _read(source)
        if (proof.get("sha256") == file_sha(path) and proof.get("revision") == DATASET_REVISION
                and proof.get("train_sha256") == file_sha(train_path) and proof.get("rows", 0) >= 1000):
            return path
    from datasets import load_dataset
    rows = load_dataset("openai/gsm8k", "main", revision=DATASET_REVISION, split="test",
                        token=False, streaming=True)
    with train_path.open(encoding="utf-8") as stream:
        train = {" ".join(json.loads(line)["prompt"].lower().split()) for line in stream if line.strip()}
    temp = path.with_suffix(".tmp")
    seen = set()
    try:
        with temp.open("w", encoding="utf-8") as sink:
            for row in rows:
                if time.monotonic() >= deadline:
                    raise TimeoutError("deadline reached while reading held-out GSM8K")
                q = row["question"]
                key = " ".join(q.lower().split())
                if key in train or key in seen:
                    continue
                seen.add(key)
                sink.write(json.dumps({"prompt": q, "answer": row["answer"]}, ensure_ascii=False) + "\n")
        if len(seen) < 1000:
            raise RuntimeError("fewer than 1000 unique held-out examples")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    publish_json(source, {"repo": "openai/gsm8k", "split": "test", "revision": DATASET_REVISION,
                          "rows": len(seen), "sha256": file_sha(path), "train_sha256": file_sha(train_path)})
    return path


def _export(folder, number, deadline):
    name = f"etapa_{number:04d}-campanha.zip"
    destination = folder / name
    temporary = folder / (name + ".tmp")
    started = time.monotonic()
    index = []
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as archive:
            for path in sorted(folder.rglob("*")):
                if not path.is_file() or path.name.endswith((".tmp", ".lock")):
                    continue
                # Avoid repacking previous exports; evaluation shards remain inputs.
                if path.parent == folder and path.suffix == ".zip":
                    continue
                if path.name == "campaign_zip_receipt.json":
                    continue
                if time.monotonic() >= deadline:
                    raise TimeoutError("tempo de empacotamento esgotado")
                member = path.relative_to(folder).as_posix()
                archive.write(path, member, compress_type=zipfile.ZIP_STORED if path.suffix in (".npz", ".zip", ".gz") else None)
                index.append({"file": member, "bytes": path.stat().st_size})
            archive.writestr("campaign_index.json", json.dumps(index, ensure_ascii=False, indent=2))
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise IOError("CRC inválido no ZIP")
        proof = {"file": name, "bytes": temporary.stat().st_size, "sha256": file_sha(temporary),
                 "seconds": time.monotonic() - started}
        os.replace(temporary, destination)
        publish_json(folder / "campaign_zip_receipt.json", proof)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def execute(drive, stages, budget_seconds=18000, download=True):
    import gc
    import torch

    started = time.monotonic()
    budget = float(budget_seconds)
    stages = list(stages)
    known = _stages()
    if not math.isfinite(budget) or budget < 60:
        raise ValueError("O orçamento precisa ser de pelo menos 60 segundos.")
    if not stages or len(stages) != len(set(stages)) or any(n not in known for n in stages):
        raise ValueError("Selecione etapas válidas e sem repetição.")
    drive = Path(drive)
    drive.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (7, 5) or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("A campanha exige uma NVIDIA T4 SM 7.5.")
    hardware = preflight()
    commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    deadline = started + budget
    job_deadline = deadline - min(RESERVE, max(15, budget * 0.1))
    training = heldout = None
    report = {"source_commit": commit, "hardware": hardware, "budget_seconds": budget,
              "campaign_status": "running", "archives": []}
    publish_json(drive / "campaign_run.json", report)
    if any(n < 4 for n in stages):
        training = drive.parent / "gsm8k-train.jsonl"
        train_corpus(training)
        heldout = _heldout(drive.parent / "gsm8k-test-heldout.jsonl", training, job_deadline)
    print(f"T4 confirmada · {len(stages)} etapas · commit {commit[:12]}", flush=True)
    for number in stages:
        if time.monotonic() >= job_deadline:
            break
        label, jobs = known[number]
        folder = _stage_path(drive, number)
        folder.mkdir(parents=True, exist_ok=True)
        publish_json(folder / "campaign_plan.json", {"stage": number, "label": label, "jobs": jobs,
                     "source_commit": commit, "hardware": hardware, "budget_seconds": budget})
        print(f"Etapa {number:04d} · {label}", flush=True)
        for original in jobs:
            if time.monotonic() >= job_deadline:
                break
            job_id = original["id"]
            job = {**original, "corpus": str(training)} if number < 4 else dict(original)
            output = folder / job_id
            output.mkdir(exist_ok=True)
            pilot_receipt = output / "pilot_receipt.json"
            eval_receipt = output / "campaign_evaluation.json"
            phase = "train"
            print(f"  {job_id}", flush=True)
            try:
                module = importlib.import_module(f"phasebrain_t4.architectures.{job_id}")
                old = _read(pilot_receipt)
                if not ((output / "latest.pt").is_file() and old.get("pilot_complete") is True):
                    result = module.run(job=job, output=output, deadline=job_deadline)
                    publish_json(pilot_receipt, result)
                    if result.get("pilot_complete") is not True:
                        print(f"  {job_id}: treino parcial", flush=True)
                        continue
                phase = "eval"
                if number >= 4:
                    from phasebrain_t4.campaign_train import evaluate
                    result = evaluate(module.Model, job, output, job_deadline)
                else:
                    from phasebrain_t4.campaign_eval import evaluate
                    result = evaluate(job, output, job_deadline, corpus=heldout)
                publish_json(eval_receipt, result)
                print(f"  {job_id}: {result.get('questions_total', 0)}/1000 perguntas", flush=True)
            except Exception as exc:
                target = eval_receipt if phase == "eval" else pilot_receipt
                previous = _read(target)
                publish_json(target, {**previous, "status": "partial", "error": f"{type(exc).__name__}: {exc}"})
                print(f"  {job_id}: {type(exc).__name__}: {exc}", flush=True)
            finally:
                gc.collect()
                torch.cuda.empty_cache()
        rows = status(drive, [number])[0]
        publish_json(folder / "campaign_stage.json", rows)
        csv_path = folder / "campaign_metrics.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as sink:
            writer = csv.DictWriter(sink, fieldnames=list(rows["jobs"][0]))
            writer.writeheader()
            writer.writerows(rows["jobs"])
        try:
            archive = _export(folder, number, deadline)
            report["archives"].append(str(archive))
        except (TimeoutError, OSError) as exc:
            report.setdefault("archive_errors", {})[number] = str(exc)
        report["stages"] = status(drive, stages)
        publish_json(drive / "campaign_run.json", report)
        print(f"Etapa {number:04d}: treino {rows['trained']}/{rows['total']} · avaliação {rows['evaluated']}/{rows['total']}", flush=True)
    report["stages"] = status(drive, stages)
    report["seconds"] = time.monotonic() - started
    report["campaign_status"] = ("ok" if all(item["fully_complete"] == item["total"] for item in report["stages"])
                                 and len(report["archives"]) == len(stages) else "partial")
    publish_json(drive / "campaign_run.json", report)
    if download:
        from phasebrain_t4.workflow import download_in_colab
        report["downloads"] = {path: download_in_colab(Path(path)) for path in report["archives"]}
        publish_json(drive / "campaign_run.json", report)
    return report
