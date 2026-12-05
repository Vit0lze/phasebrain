"""Run one architecture through the same run(job, output, deadline) entrypoint."""
import argparse
import json
from pathlib import Path
import time
import sys

# Support direct invocation from a checkout without requiring installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", type=Path, required=True, help="JSON with id, corpus, arch and training options")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget-seconds", type=float, default=1800)
    args = parser.parse_args()
    job = json.loads(args.job.read_text(encoding="utf-8"))
    arch_id = job["id"]
    if not (arch_id.replace("_", "").isalnum() and arch_id[0].islower()):
        raise ValueError("invalid architecture id")
    from importlib import import_module
    module = import_module(f"phasebrain_t4.architectures.{arch_id}")
    start = time.monotonic()
    result = module.run(job=job, output=args.output, deadline=start + args.budget_seconds)
    receipt = {"architecture": arch_id, "elapsed_seconds": time.monotonic() - start,
               "budget_seconds": args.budget_seconds, "result": result}
    (args.output / "pilot_invocation_receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False))
    if result.get("status") != "ok" and not (result.get("status") == "partial" and result.get("pilot_complete")):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
