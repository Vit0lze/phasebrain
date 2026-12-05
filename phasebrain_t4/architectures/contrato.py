"""CONTRATO hypothesis module; see source note in runtime.py."""
from .runtime import run_architecture

def run(job, output, deadline):
    return run_architecture(job, output, deadline)
