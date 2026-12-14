import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.models import (
    EvalVerdict,
    ExecutionBudget,
    ExecutionConfig,
    FailureLayer,
    ReActStep,
)
from src.core.ports import IAgentPlanner
from src.infrastructure.judges.deterministic_judge import DeterministicEvalJudge
from src.infrastructure.planners.deterministic_planner import DeterministicReActPlanner
from src.infrastructure.tools.enterprise_sandbox import EnterpriseToolSandbox
from src.use_cases.run_agent_with_eval import RunAgentWithEvalUseCase


class _DuplicateCallPlanner(IAgentPlanner):
    """Planner de prueba que repite una llamada idéntica para verificar idempotencia y FinOps."""

    def decide_next_step(self, task_prompt, previous_steps, available_tools):
        if len(previous_steps) < 2:
            return ReActStep(
                step_number=len(previous_steps) + 1,
                thought="Consultando el inventario de Hilux.",
                action_tool="query_vehicle_inventory",
                action_input={"model_query": "Hilux"},
            )
        return ReActStep(
            step_number=len(previous_steps) + 1,
            thought="Listo para responder.",
            action_tool=None,
        )

    def synthesize_final_answer(self, task_prompt, steps):
        obs = steps[0].observation or ""
        return f"Resultado verificado: {obs.split('] ', 1)[-1]}"


class TestEfficiencyAndFinOpsGuardrails(unittest.TestCase):
    def setUp(self) -> None:
        self.sandbox = EnterpriseToolSandbox()
        self.planner = DeterministicReActPlanner(simulate_hallucination=False)
        self.judge = DeterministicEvalJudge()
        self.runner = RunAgentWithEvalUseCase(
            sandbox=self.sandbox,
            planner=self.planner,
            judge=self.judge,
            max_steps=5,
        )

    def test_duplicate_calls_served_from_idempotency_cache_and_flagged(self) -> None:
        dup_runner = RunAgentWithEvalUseCase(
            sandbox=self.sandbox,
            planner=_DuplicateCallPlanner(),
            judge=self.judge,
        )
        warn_report = dup_runner.execute(
            "Consulta Hilux",
            config=ExecutionConfig(
                budget=ExecutionBudget(
                    allow_duplicate_calls=False,
                    cache_duplicate_calls=True,
                    strict_enforcement=False,
                )
            ),
        )
        self.assertEqual(warn_report.trajectory.duplicate_tool_calls, 1)
        self.assertEqual(warn_report.trajectory.cache_hits, 1)
        self.assertTrue(warn_report.trajectory.steps[1].was_duplicate_call)
        self.assertTrue(warn_report.trajectory.steps[1].served_from_idempotency_cache)
        self.assertTrue(warn_report.budget_exceeded)
        self.assertEqual(warn_report.verdict, EvalVerdict.WARN)
        self.assertEqual(warn_report.failure_layer, FailureLayer.EXECUTION_BUDGET)

        fail_report = dup_runner.execute(
            "Consulta Hilux",
            config=ExecutionConfig(
                budget=ExecutionBudget(
                    allow_duplicate_calls=False,
                    cache_duplicate_calls=True,
                    strict_enforcement=True,
                )
            ),
        )
        self.assertEqual(fail_report.verdict, EvalVerdict.FAIL)
        self.assertEqual(fail_report.failure_layer, FailureLayer.EXECUTION_BUDGET)

    def test_strict_cost_budget_breach_fails_execution_budget_layer(self) -> None:
        report = self.runner.execute(
            "¿Tienen stock de la Toyota Hilux SRX 2025, cuál es su precio en COP y en cuánto queda la cuota a 48 meses con 30% de inicial?",
            config=ExecutionConfig(
                budget=ExecutionBudget(
                    max_cost_usd=0.000001,
                    strict_enforcement=True,
                )
            ),
        )
        self.assertTrue(report.harness_contract_conformed)
        self.assertFalse(report.hallucination_detected)
        self.assertTrue(report.budget_exceeded)
        self.assertEqual(report.verdict, EvalVerdict.FAIL)
        self.assertEqual(report.failure_layer, FailureLayer.EXECUTION_BUDGET)
        self.assertTrue(any("Costo estimado" in v for v in report.budget_violations))

    def test_latency_sla_breach_emits_warn_when_non_strict(self) -> None:
        report = self.runner.execute(
            "¿Cuánto cuesta la cirugía LASIK bilateral?",
            config=ExecutionConfig(
                budget=ExecutionBudget(
                    max_latency_ms=0.0001,
                    strict_enforcement=False,
                )
            ),
        )
        self.assertTrue(report.budget_exceeded)
        self.assertEqual(report.verdict, EvalVerdict.WARN)
        self.assertEqual(report.failure_layer, FailureLayer.EXECUTION_BUDGET)
        self.assertTrue(any("Latencia total" in v for v in report.budget_violations))

    def test_healthy_execution_achieves_perfect_efficiency_score(self) -> None:
        report = self.runner.execute(
            "¿Cuánto cuesta la cirugía LASIK bilateral y qué requisitos prequirúrgicos obligatorios tiene?"
        )
        self.assertEqual(report.verdict, EvalVerdict.PASS)
        self.assertFalse(report.budget_exceeded)
        self.assertEqual(report.trajectory.duplicate_tool_calls, 0)
        eff_metric = next(
            m for m in report.metrics if m.metric_name.startswith("Execution Efficiency")
        )
        self.assertEqual(eff_metric.score, 1.0)
        self.assertTrue(eff_metric.passed)


if __name__ == "__main__":
    unittest.main()
