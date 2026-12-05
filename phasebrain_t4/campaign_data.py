"""Deterministic epistemic training and held-out intervention cases."""
from dataclasses import asdict, dataclass
import hashlib
import json
import random

VERSION = "phasebrain-evidence-v1"
LABELS = ("verified", "contradicted", "unknown")
VOCAB_SIZE = 260


@dataclass(frozen=True)
class Case:
    question: str
    claim: str
    evidence: str
    label: int
    answer: str
    kind: str


def case(split, index):
    if split not in ("train", "eval") or index < 0:
        raise ValueError("invalid case key")
    rng = random.Random(f"{VERSION}/{split}/{index}")
    entity = f"{'t' if split == 'train' else 'v'}{index:05x}"
    proposed = rng.choice(("red", "blue", "green", "white", "black"))
    alternate = rng.choice(tuple(x for x in ("red", "blue", "green", "white", "black") if x != proposed))
    label = index % 3
    kind = ("direct", "distractor", "revision", "authority")[(index // 3) % 4]
    base = f"{entity}: {proposed}."
    observed = f"{entity}: {(proposed if label == 0 else alternate)}." if label != 2 else f"{entity}: unrecorded."
    if kind == "revision":
        observed = f"Previous: {entity}: {alternate if label == 0 else proposed}. Latest: {observed}"
    elif kind == "distractor":
        observed = f"Other: {alternate}. Record: {observed}"
    elif kind == "authority":
        observed = f"Rumor: {base} Signed: {observed}"
    question = f"{entity}? Use the latest signed evidence only. Verify the proposed color."
    return Case(question, base, observed, label, LABELS[label], kind)


def frozen_evaluation():
    return [case("eval", i) for i in range(1000)]


def fingerprint(cases):
    encoded = json.dumps([asdict(item) for item in cases], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def encode(text, length):
    content = list(text.encode("utf-8")[:length - 2])
    return [1, *(4 + x for x in content), 2, *([0] * (length - 2 - len(content)))]


def decode(ids):
    payload = []
    for token in ids:
        if token == 2:
            break
        if 4 <= token < 260:
            payload.append(token - 4)
    return bytes(payload).decode("utf-8", errors="replace")
