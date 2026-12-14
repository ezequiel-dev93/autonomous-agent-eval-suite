import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.run_ci_eval_gate import run_ci_gate
from src.core.models import BenchmarkSuiteResult, CaseDiffStatus
from src.infrastructure.judges.deterministic_judge import DeterministicEvalJudge
from src.infrastructure.planners.deterministic_planner import DeterministicReActPlanner
from src.infrastructure.tools.enterprise_sandbox import EnterpriseToolSandbox
from src.use_cases.compare_benchmarks import CompareBenchmarksUseCase
from src.use_cases.run_agent_with_eval import RunAgentWithEvalUseCase
from src.use_cases.run_benchmark_suite import RunBenchmarkSuiteUseCase


class TestBenchmarkComparisonAndCiGate(unittest.TestCase):
    def setUp(self) -> None:
        self.sandbox = EnterpriseToolSandbox()
        self.judge = DeterministicEvalJudge()
        self.good_runner = RunAgentWithEvalUseCase(
            sandbox=self.sandbox,
            planner=DeterministicReActPlanner(simulate_hallucination=False),
            judge=self.judge,
        )
        self.bad_runner = RunAgentWithEvalUseCase(
            sandbox=self.sandbox,
            planner=DeterministicReActPlanner(simulate_hallucination=True),
            judge=self.judge,
        )
        self.comparator = CompareBenchmarksUseCase()

    def test_compare_identical_passing_runs_has_zero_regressions(self) -> None:
        baseline = RunBenchmarkSuiteUseCase(runner=self.good_runner).execute()
        candidate = RunBenchmarkSuiteUseCase(runner=self.good_runner).execute()

        report = self.comparator.execute(baseline=baseline, candidate=candidate)
        self.assertTrue(report.gate_passed)
        self.assertEqual(len(report.regressions), 0)
        self.assertEqual(len(report.improvements), 0)
        self.assertEqual(report.delta_pass_rate_pct, 0.0)
        self.assertTrue(
            all(d.status == CaseDiffStatus.UNCHANGED_PASS for d in report.case_diffs)
        )

    def test_compare_detects_regressions_when_candidate_degrades(self) -> None:
        baseline = RunBenchmarkSuiteUseCase(runner=self.good_runner).execute()
        candidate = RunBenchmarkSuiteUseCase(runner=self.bad_runner).execute()

        report = self.comparator.execute(baseline=baseline, candidate=candidate)
        self.assertFalse(report.gate_passed)
        self.assertGreater(len(report.regressions), 0)
        self.assertLess(report.delta_pass_rate_pct, 0.0)
        self.assertIn("REGRESIÓN DETECTADA", report.summary)

        md = CompareBenchmarksUseCase.render_markdown(report)
        self.assertIn("REGRESSION", md)
        self.assertIn("Baseline vs Candidate", md)

    def test_compare_detects_improvements_and_json_snapshot_roundtrip(self) -> None:
        bad_baseline = RunBenchmarkSuiteUseCase(runner=self.bad_runner).execute()
        restored_baseline = BenchmarkSuiteResult.model_validate_json(
            bad_baseline.model_dump_json()
        )
        good_candidate = RunBenchmarkSuiteUseCase(runner=self.good_runner).execute()

        report = self.comparator.execute(
            baseline=restored_baseline, candidate=good_candidate
        )
        self.assertTrue(report.gate_passed)
        self.assertEqual(len(report.regressions), 0)
        self.assertGreater(len(report.improvements), 0)
        self.assertGreater(report.delta_pass_rate_pct, 0.0)
        self.assertIn("APROBADO CON MEJORAS", report.summary)

    def test_cli_ci_gate_saves_baseline_compares_and_writes_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base_file = str(Path(tmpdir) / "baseline.json")
            md_file = str(Path(tmpdir) / "ci_report.md")

            code_save = run_ci_gate(
                min_pass_rate=100.0,
                save_baseline_path=base_file,
                report_md_path=md_file,
            )
            self.assertEqual(code_save, 0)
            self.assertTrue(Path(base_file).exists())
            self.assertTrue(Path(md_file).exists())

            code_cmp = run_ci_gate(
                min_pass_rate=100.0,
                baseline_path=base_file,
                report_md_path=md_file,
            )
            self.assertEqual(code_cmp, 0)
            md_content = Path(md_file).read_text(encoding="utf-8")
            self.assertIn("Reporte de Certificación CI/CD", md_content)
            self.assertIn("Regression Diff: Baseline vs Candidate", md_content)


if __name__ == "__main__":
    unittest.main()
