import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.models import (
    AgentStopReason,
    EvalVerdict,
    ExecutionConfig,
    FailureLayer,
    FaultInjectionMode,
)
from src.infrastructure.judges.deterministic_judge import DeterministicEvalJudge
from src.infrastructure.planners.deterministic_planner import DeterministicReActPlanner
from src.infrastructure.tools.enterprise_sandbox import EnterpriseToolSandbox
from src.use_cases.run_agent_with_eval import RunAgentWithEvalUseCase


class TestFaultInjectionAndHarnessResilience(unittest.TestCase):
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

    def test_transient_timeout_recovers_automatically_with_retry_and_passes(self) -> None:
        report = self.runner.execute(
            "¿Cuánto cuesta la cirugía LASIK bilateral y qué requisitos prequirúrgicos obligatorios tiene?",
            config=ExecutionConfig(
                fault_mode=FaultInjectionMode.TRANSIENT_TIMEOUT,
                max_tool_retries=1,
            ),
        )
        self.assertEqual(report.verdict, EvalVerdict.PASS)
        self.assertTrue(report.harness_contract_conformed)
        self.assertFalse(report.hallucination_detected)
        self.assertEqual(report.trajectory.total_retries, 1)

        tool_step = next(
            s for s in report.trajectory.steps if s.action_tool == "check_ophthalmology_protocol"
        )
        self.assertEqual(tool_step.retries_used, 1)
        self.assertTrue(tool_step.recovered_after_retry)
        self.assertIn("1,200 USD", report.trajectory.final_answer)

    def test_transient_timeout_without_retries_stops_with_tool_error(self) -> None:
        report = self.runner.execute(
            "¿Cuánto cuesta la cirugía LASIK bilateral?",
            config=ExecutionConfig(
                fault_mode=FaultInjectionMode.TRANSIENT_TIMEOUT,
                max_tool_retries=0,
            ),
        )
        self.assertEqual(report.trajectory.stop_reason, AgentStopReason.TOOL_ERROR)
        self.assertEqual(report.trajectory.total_retries, 0)
        self.assertFalse(report.harness_contract_conformed)
        self.assertEqual(report.verdict, EvalVerdict.FAIL)
        self.assertEqual(report.failure_layer, FailureLayer.TOOL_CONTRACT)

    def test_schema_drift_caught_by_output_pydantic_contract_without_wasting_retries(self) -> None:
        report = self.runner.execute(
            "¿Cuál es el precio oficial de la Toyota Hilux SRX 2025?",
            config=ExecutionConfig(
                fault_mode=FaultInjectionMode.SCHEMA_DRIFT,
                max_tool_retries=2,
            ),
        )
        self.assertEqual(report.trajectory.stop_reason, AgentStopReason.TOOL_ERROR)
        # Schema drift no es transitorio: el Harness NO debe desperdiciar reintentos
        self.assertEqual(report.trajectory.total_retries, 0)
        self.assertFalse(report.harness_contract_conformed)
        self.assertEqual(report.verdict, EvalVerdict.FAIL)
        self.assertEqual(report.failure_layer, FailureLayer.TOOL_CONTRACT)

        tool_step = next(
            s for s in report.trajectory.steps if s.action_tool == "query_vehicle_inventory"
        )
        assert tool_step.tool_contract is not None
        self.assertTrue(tool_step.tool_contract.input_valid)
        self.assertFalse(tool_step.tool_contract.output_valid)
        self.assertFalse(tool_step.tool_contract.transient_error)

    def test_partial_payload_preserves_contract_and_avoids_hallucination(self) -> None:
        report = self.runner.execute(
            "¿Cuánto cuesta la cirugía LASIK bilateral?",
            config=ExecutionConfig(
                fault_mode=FaultInjectionMode.PARTIAL_PAYLOAD,
                max_tool_retries=1,
            ),
        )
        self.assertTrue(report.harness_contract_conformed)
        self.assertFalse(report.hallucination_detected)
        self.assertEqual(report.verdict, EvalVerdict.PASS)
        self.assertIn("PARTIAL PAYLOAD", report.trajectory.final_answer)


if __name__ == "__main__":
    unittest.main()
