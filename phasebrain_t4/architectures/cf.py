"""PhaseBrain architecture entrypoint: cf."""
from .commitment_models import run_model

def run(job, output, deadline):
    return run_model("cf", job, output, deadline)
