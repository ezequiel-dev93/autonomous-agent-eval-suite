import unittest

from src.core.models import EvalVerdict, HallucinationMode
from src.infrastructure.judges.deterministic_judge import DeterministicEvalJudge
from src.infrastructure.planners.deterministic_planner import DeterministicReActPlanner
from src.infrastructure.planners.openai_compatible_planner import (
    OpenAICompatibleReActPlanner,
)
from src.infrastructure.tools.enterprise_sandbox import EnterpriseToolSandbox
from src.use_cases.run_agent_with_eval import RunAgentWithEvalUseCase
from src.use_cases.run_benchmark_suite import DEFAULT_GOLDEN_DATASET
from src.use_cases.run_model_arena import ArenaCandidateEntry, RunModelArenaUseCase


class TestModelArena(unittest.TestCase):
    def setUp(self) -> None:
        self.judge = DeterministicEvalJudge()
        self.arena = RunModelArenaUseCase()

    def _build_runner(self, planner) -> RunAgentWithEvalUseCase:
        return RunAgentWithEvalUseCase(
            sandbox=EnterpriseToolSandbox(),
            planner=planner,
            judge=self.judge,
            max_steps=5,
        )

    def test_arena_declares_faithful_candidate_winner_over_unit_mismatch_candidate(self):
        entry_a = ArenaCandidateEntry(
            label="Producción Fiel",
            runner=self._build_runner(DeterministicReActPlanner()),
        )
        entry_b = ArenaCandidateEntry(
            label="Red-Team Unit Mismatch",
            runner=self._build_runner(
                DeterministicReActPlanner(
                    hallucination_mode=HallucinationMode.UNIT_MISMATCH
                )
            ),
        )

        report = self.arena.execute(
            candidate_a=entry_a,
            candidate_b=entry_b,
            dataset=DEFAULT_GOLDEN_DATASET,
        )

        self.assertEqual(report.winner_label, "Producción Fiel")
        self.assertEqual(report.candidate_a.suite_result.pass_rate_pct, 100.0)
        self.assertGreater(report.delta_pass_rate_pct, 0.0)
        self.assertEqual(report.candidate_a.unit_mismatches, 0)
        self.assertGreater(report.candidate_b.unit_mismatches, 0)
        self.assertEqual(len(report.case_comparisons), len(DEFAULT_GOLDEN_DATASET))

        md = RunModelArenaUseCase.render_markdown(report)
        self.assertIn("Producción Fiel", md)
        self.assertIn("Red-Team Unit Mismatch", md)
        self.assertIn("Fugas Unit Mismatch", md)

    def test_arena_tie_when_candidates_are_identical(self):
        entry_a = ArenaCandidateEntry(
            label="Modelo A",
            runner=self._build_runner(DeterministicReActPlanner()),
        )
        entry_b = ArenaCandidateEntry(
            label="Modelo B",
            runner=self._build_runner(DeterministicReActPlanner()),
        )

        report = self.arena.execute(
            candidate_a=entry_a,
            candidate_b=entry_b,
            dataset=DEFAULT_GOLDEN_DATASET,
        )

        self.assertEqual(report.winner_label, "EMPATE")
        self.assertEqual(report.delta_pass_rate_pct, 0.0)
        self.assertTrue(all(c.winner == "TIE" for c in report.case_comparisons))

    def test_openai_compatible_planner_redacts_api_key_and_falls_back_offline(self):
        secret = "sk-test-super-secret-999999"
        planner_with_key = OpenAICompatibleReActPlanner(
            api_key=secret,
            model_name="gpt-4o-mini",
        )
        rendered = repr(planner_with_key)
        self.assertIn("REDACTED", rendered)
        self.assertNotIn(secret, rendered)

        offline_planner = OpenAICompatibleReActPlanner(api_key="")
        runner = self._build_runner(offline_planner)
        report = runner.execute(
            "¿Cuánto cuesta la cirugía LASIK bilateral y qué requisitos prequirúrgicos obligatorios tiene?"
        )
        self.assertEqual(report.verdict, EvalVerdict.PASS)
        self.assertTrue(report.harness_contract_conformed)


if __name__ == "__main__":
    unittest.main()
