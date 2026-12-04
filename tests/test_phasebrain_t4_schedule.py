import unittest

from phasebrain_t4.schedule import (
    JobObservation,
    MissingObservationError,
    PlannedJob,
    RunBudget,
    SourceCommit,
    SourceCommitManifest,
    choose_serial_jobs,
    summarize_observations,
)


STAGES = frozenset({"train", "eval", "traces"})


class ScheduleTests(unittest.TestCase):
    def test_small_sample_uses_observed_max_and_no_p99(self):
        observations = [
            JobObservation("fit", 12, STAGES),
            JobObservation("fit", 18, STAGES),
            JobObservation("fit", 15, STAGES),
        ]
        summary = summarize_observations(observations)["fit"]
        self.assertEqual(summary.typical_seconds, 15)
        self.assertEqual(summary.observed_max_seconds, 18)
        self.assertIsNone(summary.p99_seconds)
        self.assertEqual(summary.planning_seconds, 18)

    def test_p99_only_reported_at_one_hundred_samples(self):
        observations = [JobObservation("fit", float(i + 1), STAGES) for i in range(100)]
        summary = summarize_observations(observations)["fit"]
        self.assertEqual(summary.p99_seconds, 99)
        self.assertEqual(summary.planning_basis, "nearest_rank_p99")

    def test_requires_complete_e2e_observations(self):
        with self.assertRaisesRegex(ValueError, "include train, eval, and traces"):
            JobObservation("fit", 10, frozenset({"train", "eval"}))
        with self.assertRaisesRegex(ValueError, "incomplete jobs"):
            JobObservation("fit", 10, STAGES, completed=False)

    def test_budget_reserves_save_and_package_and_selects_serial_prefix(self):
        summary = summarize_observations([JobObservation("fit", 60, STAGES)])
        budget = RunBudget(limit_seconds=200, save_seconds=20, package_seconds=30)
        jobs = [PlannedJob("a", "fit"), PlannedJob("b", "fit"), PlannedJob("c", "fit")]
        plan = choose_serial_jobs(jobs, summary, budget)
        self.assertEqual([job.job_id for job in plan.selected], ["a", "b"])
        self.assertEqual([job.job_id for job in plan.deferred], ["c"])
        self.assertEqual(plan.estimated_job_seconds, 120)
        self.assertEqual(plan.remaining_seconds, 30)

    def test_unknown_kind_fails_closed(self):
        with self.assertRaises(MissingObservationError):
            choose_serial_jobs([PlannedJob("a", "unknown")], {}, RunBudget())

    def test_source_manifest_is_immutable_snapshot_without_catalog(self):
        source_list = [SourceCommit("trainer", "a" * 40)]
        manifest = SourceCommitManifest(source_list)
        source_list.append(SourceCommit("later catalog", "b" * 40))
        self.assertEqual(len(manifest.entries), 1)
        self.assertIsInstance(manifest.entries, tuple)
        with self.assertRaises((AttributeError, TypeError)):
            manifest.entries += (SourceCommit("new", "c" * 40),)


if __name__ == "__main__":
    unittest.main()
