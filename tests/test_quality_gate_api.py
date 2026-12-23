import json
import unittest

from fastapi.testclient import TestClient

from src.core.models import ExecutionConfig, HallucinationMode
from src.infrastructure.api.quality_gate_api import create_quality_gate_app
from src.infrastructure.judges.deterministic_judge import DeterministicEvalJudge
from src.infrastructure.planners.deterministic_planner import DeterministicReActPlanner
from src.infrastructure.tools.enterprise_sandbox import EnterpriseToolSandbox
from src.use_cases.run_agent_with_eval import RunAgentWithEvalUseCase


class TestQualityGateFastApi(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(create_quality_gate_app(api_key=""))
        self.runner = RunAgentWithEvalUseCase(
            sandbox=EnterpriseToolSandbox(),
            planner=DeterministicReActPlanner(),
            judge=DeterministicEvalJudge(),
            max_steps=5,
        )

    def test_health_endpoint_reports_v4_and_golden_dataset_size(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["version"], "4.0.0")
        self.assertEqual(body["architecture"], "hexagonal")
        self.assertEqual(body["golden_dataset_cases"], 14)

    def test_evaluate_endpoint_passes_grounded_trajectory_and_sets_headers(self) -> None:
        local_report = self.runner.execute(
            "¿Cuánto cuesta la cirugía LASIK bilateral y qué requisitos prequirúrgicos obligatorios tiene?"
        )
        resp = self.client.post(
            "/v1/evaluate",
            json={"trajectory": local_report.trajectory.model_dump(mode="json")},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["verdict"], "PASS")
        self.assertEqual(body["failure_layer"], "NONE")
        self.assertEqual(resp.headers.get("X-Eval-Verdict"), "PASS")
        self.assertEqual(resp.headers.get("X-Failure-Layer"), "NONE")
        self.assertEqual(
            resp.headers.get("X-Trace-Id"), local_report.trajectory.trace_id
        )

    def test_evaluate_endpoint_blocks_unit_mismatch_hallucination(self) -> None:
        bad_report = self.runner.execute(
            "¿Cuánto cuesta la cirugía LASIK bilateral y qué requisitos prequirúrgicos obligatorios tiene?",
            config=ExecutionConfig(hallucination_mode=HallucinationMode.UNIT_MISMATCH),
        )
        resp = self.client.post(
            "/v1/evaluate",
            json={"trajectory": bad_report.trajectory.model_dump(mode="json")},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["verdict"], "FAIL")
        self.assertEqual(body["failure_layer"], "MODEL_FAITHFULNESS")
        self.assertTrue(body["unit_mismatch_detected"])
        self.assertEqual(resp.headers.get("X-Eval-Verdict"), "FAIL")

    def test_replay_endpoint_detects_legacy_pass_and_returns_otel_spans(self) -> None:
        bad_report = self.runner.execute(
            "¿Cuánto cuesta la cirugía LASIK bilateral y qué requisitos prequirúrgicos obligatorios tiene?",
            config=ExecutionConfig(hallucination_mode=HallucinationMode.UNIT_MISMATCH),
        )
        legacy_payload = bad_report.model_dump(mode="json")
        legacy_payload["verdict"] = "PASS"
        legacy_payload["overall_score"] = 0.99

        resp = self.client.post(
            "/v1/replay",
            json={
                "raw_payload": json.dumps(legacy_payload, ensure_ascii=False),
                "include_otel_spans": True,
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["replay"]["verdict_changed"])
        self.assertEqual(body["replay"]["original_verdict"], "PASS")
        self.assertEqual(body["replay"]["replayed_report"]["verdict"], "FAIL")
        self.assertIn("resourceSpans", body["otel_spans"])

        bad_json_resp = self.client.post(
            "/v1/replay",
            json={"raw_payload": "{not-valid-json"},
        )
        self.assertEqual(bad_json_resp.status_code, 400)

    def test_benchmark_endpoint_runs_subset_and_returns_404_for_unknown_ids(self) -> None:
        resp = self.client.post(
            "/v1/benchmark",
            json={
                "min_pass_rate_pct": 100.0,
                "case_ids": ["EVAL-AUTO-01", "EVAL-FRESH-04"],
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["gate_passed"])
        self.assertEqual(body["suite_result"]["total_cases"], 2)
        self.assertEqual(body["suite_result"]["pass_rate_pct"], 100.0)
        self.assertEqual(resp.headers.get("X-Gate-Passed"), "true")
        self.assertIn("EVAL-FRESH-04", body["markdown_report"])

        not_found = self.client.post(
            "/v1/benchmark",
            json={"case_ids": ["DOES-NOT-EXIST"]},
        )
        self.assertEqual(not_found.status_code, 404)

    def test_api_key_protection_enforces_401_and_allows_valid_key(self) -> None:
        secured_client = TestClient(
            create_quality_gate_app(api_key="secret-eval-gate-token")
        )
        self.assertEqual(secured_client.get("/health").status_code, 200)

        missing_key = secured_client.post(
            "/v1/benchmark", json={"case_ids": ["EVAL-AUTO-01"]}
        )
        self.assertEqual(missing_key.status_code, 401)

        wrong_key = secured_client.post(
            "/v1/benchmark",
            json={"case_ids": ["EVAL-AUTO-01"]},
            headers={"X-API-Key": "wrong-token"},
        )
        self.assertEqual(wrong_key.status_code, 401)

        valid_key = secured_client.post(
            "/v1/benchmark",
            json={"case_ids": ["EVAL-AUTO-01"]},
            headers={"X-API-Key": "secret-eval-gate-token"},
        )
        self.assertEqual(valid_key.status_code, 200)


if __name__ == "__main__":
    unittest.main()
