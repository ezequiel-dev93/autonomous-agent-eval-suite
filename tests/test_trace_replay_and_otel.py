import json
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.models import (
    AgentTrajectory,
    EvalVerdict,
    ExecutionConfig,
    FailureLayer,
    HallucinationMode,
    ReActStep,
)
from src.infrastructure.judges.deterministic_judge import DeterministicEvalJudge
from src.infrastructure.planners.deterministic_planner import DeterministicReActPlanner
from src.infrastructure.tools.enterprise_sandbox import EnterpriseToolSandbox
from src.use_cases.replay_trace import ReplayTraceUseCase
from src.use_cases.run_agent_with_eval import RunAgentWithEvalUseCase


class TestTraceReplayAndOpenTelemetryExport(unittest.TestCase):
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
        self.replay_uc = ReplayTraceUseCase(judge=self.judge)

    def test_jsonl_export_and_offline_replay_roundtrip_is_consistent(self) -> None:
        original = self.runner.execute(
            "¿Cuánto cuesta la cirugía LASIK bilateral y qué requisitos prequirúrgicos obligatorios tiene?"
        )
        jsonl_blob = ReplayTraceUseCase.export_jsonl([original])
        self.assertEqual(len(jsonl_blob.strip().splitlines()), 1)

        replay_res = self.replay_uc.replay_from_json(jsonl_blob)
        self.assertEqual(replay_res.trace_id, original.trajectory.trace_id)
        self.assertEqual(replay_res.original_verdict, EvalVerdict.PASS)
        self.assertEqual(replay_res.replayed_report.verdict, EvalVerdict.PASS)
        self.assertFalse(replay_res.verdict_changed)

    def test_offline_replay_catches_legacy_pass_that_hid_unit_mismatch(self) -> None:
        bad_report = self.runner.execute(
            "¿Cuánto cuesta la cirugía LASIK bilateral?",
            config=ExecutionConfig(hallucination_mode=HallucinationMode.UNIT_MISMATCH),
        )
        legacy_dict = bad_report.model_dump(mode="json")
        # Simula una corrida antigua que un juez v1.0 aprobó falsamente como PASS
        legacy_dict["verdict"] = "PASS"
        legacy_dict["overall_score"] = 0.99

        replay_res = self.replay_uc.replay_from_json(json.dumps(legacy_dict))
        self.assertTrue(replay_res.verdict_changed)
        self.assertEqual(replay_res.original_verdict, EvalVerdict.PASS)
        self.assertEqual(replay_res.replayed_report.verdict, EvalVerdict.FAIL)
        self.assertEqual(
            replay_res.replayed_report.failure_layer, FailureLayer.MODEL_FAITHFULNESS
        )
        self.assertTrue(replay_res.replayed_report.unit_mismatch_detected)
        self.assertIn("CAMBIO DE VEREDICTO", replay_res.summary)

    def test_replay_external_raw_agent_trajectory_json_at_zero_cost(self) -> None:
        external_traj = AgentTrajectory(
            task_prompt="¿Cuál es el arancel de LASIK?",
            steps=[
                ReActStep(
                    step_number=1,
                    thought="Consultando arancel oficial.",
                    action_tool="check_ophthalmology_protocol",
                    action_input={"procedure": "LASIK"},
                    observation="[OBSERVATION: check_ophthalmology_protocol] Arancel Oficial: 1,200 USD (ambos ojos).",
                    latency_ms=12.5,
                )
            ],
            final_answer="El arancel oficial de LASIK bilateral es de 1,200 USD para ambos ojos.",
            total_latency_ms=15.0,
        )
        replay_res = self.replay_uc.replay_from_json(external_traj.model_dump_json())
        self.assertEqual(replay_res.source_format, "agent_trajectory_json")
        self.assertIsNone(replay_res.original_verdict)
        self.assertFalse(replay_res.verdict_changed)
        self.assertEqual(replay_res.replayed_report.verdict, EvalVerdict.PASS)

    def test_opentelemetry_span_export_produces_valid_otlp_hierarchy(self) -> None:
        report = self.runner.execute(
            "¿Tienen stock de la Toyota Hilux SRX 2025, cuál es su precio en COP y en cuánto queda la cuota a 48 meses con 30% de inicial?"
        )
        otel = ReplayTraceUseCase.export_opentelemetry_spans(report)
        self.assertIn("resourceSpans", otel)
        spans = otel["resourceSpans"][0]["scopeSpans"][0]["spans"]

        # 1 root span + N step child spans
        self.assertEqual(len(spans), 1 + len(report.trajectory.steps))
        root_span = spans[0]
        self.assertEqual(root_span["name"], "agent.harness.run")
        self.assertEqual(root_span["traceId"], report.trajectory.trace_id)

        root_attr_keys = {a["key"] for a in root_span["attributes"]}
        self.assertIn("agent.verdict", root_attr_keys)
        self.assertIn("agent.failure_layer", root_attr_keys)
        self.assertIn("gen_ai.usage.estimated_cost_usd", root_attr_keys)

        for child in spans[1:]:
            self.assertEqual(child["traceId"], root_span["traceId"])
            self.assertEqual(child["parentSpanId"], root_span["spanId"])


if __name__ == "__main__":
    unittest.main()
