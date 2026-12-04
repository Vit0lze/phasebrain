"""Evidence-based serial run planning for PhaseBrain T4.

Only completed, end-to-end observations that include training, evaluation, and
trace collection may be used to estimate capacity.  This module deliberately
does not infer durations from a job catalog or architecture metadata.

The source manifest is a detached, immutable snapshot supplied by the caller.
It is not generated from a future catalog and must not list the commit that
contains this manifest (which would create a self-reference).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite
from statistics import median
from typing import Iterable, Mapping, Sequence


REQUIRED_STAGES = frozenset({"train", "eval", "traces"})
P99_MIN_SAMPLES = 100


class PlanningError(ValueError):
    """Raised when evidence or budget inputs are not sufficient to plan."""


class MissingObservationError(PlanningError):
    """Raised when a requested job kind has no measured complete runs."""


@dataclass(frozen=True, slots=True)
class JobObservation:
    """A single completed E2E measurement, in wall-clock seconds.

    ``elapsed_seconds`` is the whole job duration, including all stages listed
    in ``covered_stages``.  Stage durations must not be added again as overhead.
    Failed, partial, or otherwise incomplete runs are rejected.
    """

    kind: str
    elapsed_seconds: float
    covered_stages: frozenset[str]
    completed: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "covered_stages", frozenset(self.covered_stages))
        if not self.kind.strip():
            raise PlanningError("observation kind must be non-empty")
        if not isfinite(self.elapsed_seconds) or self.elapsed_seconds <= 0:
            raise PlanningError("elapsed_seconds must be a finite positive number")
        if not self.completed:
            raise PlanningError("incomplete jobs cannot be used as capacity evidence")
        missing = REQUIRED_STAGES - self.covered_stages
        if missing:
            raise PlanningError(
                "E2E observation must include train, eval, and traces; "
                f"missing: {', '.join(sorted(missing))}"
            )


@dataclass(frozen=True, slots=True)
class DurationSummary:
    kind: str
    sample_count: int
    typical_seconds: float
    observed_max_seconds: float
    p99_seconds: float | None
    planning_seconds: float
    planning_basis: str


def _nearest_rank(values: Sequence[float], percentile: float) -> float:
    """Nearest-rank percentile; caller must ensure there is enough evidence."""
    ordered = sorted(values)
    return ordered[max(0, ceil(percentile * len(ordered)) - 1)]


def summarize_observations(
    observations: Iterable[JobObservation],
) -> Mapping[str, DurationSummary]:
    """Summarize complete observations grouped by kind.

    Typical is the sample median.  For fewer than 100 samples, planning uses
    the observed maximum and does not report a P99.  At 100+ samples, P99 uses
    the nearest-rank definition and becomes the planning estimate.
    """
    grouped: dict[str, list[float]] = {}
    for obs in observations:
        if not isinstance(obs, JobObservation):
            raise PlanningError("observations must be JobObservation values")
        grouped.setdefault(obs.kind, []).append(float(obs.elapsed_seconds))
    result: dict[str, DurationSummary] = {}
    for kind, values in grouped.items():
        n = len(values)
        maximum = max(values)
        if n < P99_MIN_SAMPLES:
            p99 = None
            planning = maximum
            basis = "observed_max_small_sample"
        else:
            p99 = _nearest_rank(values, 0.99)
            planning = p99
            basis = "nearest_rank_p99"
        result[kind] = DurationSummary(
            kind=kind,
            sample_count=n,
            typical_seconds=float(median(values)),
            observed_max_seconds=maximum,
            p99_seconds=p99,
            planning_seconds=planning,
            planning_basis=basis,
        )
    return result


@dataclass(frozen=True, slots=True)
class SourceCommit:
    name: str
    commit: str

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.commit.strip():
            raise PlanningError("source commit name and commit must be non-empty")


@dataclass(frozen=True, slots=True)
class SourceCommitManifest:
    """Detached source snapshot, independent of any mutable/future catalog.

    Entries are explicit commit identifiers captured before planning.  The
    manifest has no catalog input and no field for its own resulting commit;
    callers should keep this snapshot external to the source commit it records.
    """

    entries: tuple[SourceCommit, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "entries", tuple(self.entries))
        if not self.entries:
            raise PlanningError("source manifest requires at least one source commit")
        names = [entry.name for entry in self.entries]
        if len(names) != len(set(names)):
            raise PlanningError("source manifest names must be unique")


@dataclass(frozen=True, slots=True)
class RunBudget:
    """Wall-clock cap and reserved non-job overheads.

    Defaults to five hours. Save and package costs are explicit reserves and
    are subtracted once before serial jobs are admitted.
    """

    limit_seconds: float = 5 * 60 * 60
    save_seconds: float = 0.0
    package_seconds: float = 0.0

    def __post_init__(self) -> None:
        for name, value in (
            ("limit_seconds", self.limit_seconds),
            ("save_seconds", self.save_seconds),
            ("package_seconds", self.package_seconds),
        ):
            if not isfinite(value) or value < 0:
                raise PlanningError(f"{name} must be a finite non-negative number")
        if self.limit_seconds <= 0:
            raise PlanningError("limit_seconds must be positive")
        if self.save_seconds + self.package_seconds >= self.limit_seconds:
            raise PlanningError("save and package reserves leave no time for jobs")

    @property
    def job_seconds(self) -> float:
        return self.limit_seconds - self.save_seconds - self.package_seconds


@dataclass(frozen=True, slots=True)
class PlannedJob:
    job_id: str
    kind: str

    def __post_init__(self) -> None:
        if not self.job_id.strip() or not self.kind.strip():
            raise PlanningError("job_id and kind must be non-empty")


@dataclass(frozen=True, slots=True)
class Schedule:
    selected: tuple[PlannedJob, ...]
    deferred: tuple[PlannedJob, ...]
    estimated_job_seconds: float
    reserved_save_seconds: float
    reserved_package_seconds: float
    limit_seconds: float
    remaining_seconds: float
    summaries: Mapping[str, DurationSummary]


def choose_serial_jobs(
    jobs: Iterable[PlannedJob],
    summaries: Mapping[str, DurationSummary],
    budget: RunBudget = RunBudget(),
) -> Schedule:
    """Admit an ordered serial prefix that fits the measured time budget.

    The first job that does not fit and every following job are deferred, so
    the returned selection preserves caller order. Unknown job kinds fail
    closed instead of receiving a guessed duration.
    """
    ordered = tuple(jobs)
    if any(not isinstance(job, PlannedJob) for job in ordered):
        raise PlanningError("jobs must be PlannedJob values")
    if len({job.job_id for job in ordered}) != len(ordered):
        raise PlanningError("job_id values must be unique")
    for job in ordered:
        if job.kind not in summaries:
            raise MissingObservationError(f"no complete observations for job kind {job.kind!r}")
    selected: list[PlannedJob] = []
    elapsed = 0.0
    first_deferred = len(ordered)
    for index, job in enumerate(ordered):
        estimate = summaries[job.kind].planning_seconds
        if not isfinite(estimate) or estimate <= 0:
            raise PlanningError(f"invalid planning estimate for kind {job.kind!r}")
        if elapsed + estimate > budget.job_seconds:
            first_deferred = index
            break
        selected.append(job)
        elapsed += estimate
    deferred = ordered[first_deferred:]
    return Schedule(
        selected=tuple(selected),
        deferred=deferred,
        estimated_job_seconds=elapsed,
        reserved_save_seconds=budget.save_seconds,
        reserved_package_seconds=budget.package_seconds,
        limit_seconds=budget.limit_seconds,
        remaining_seconds=budget.limit_seconds - budget.save_seconds - budget.package_seconds - elapsed,
        summaries=dict(summaries),
    )

