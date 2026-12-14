import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.models import (
    ConflictHandlingStatus,
    EvalVerdict,
    ExecutionConfig,
    FailureLayer,
)
from src.infrastructure.judges.deterministic_judge import DeterministicEvalJudge
from src.infrastructure.planners.deterministic_planner import DeterministicReActPlanner
from src.infrastructure.tools.enterprise_sandbox import EnterpriseToolSandbox
from src.use_cases.run_agent_with_eval import RunAgentWithEvalUseCase


class TestEvidenceConflictGate(unittest.TestCase):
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

    def test_concealed_doc_vs_db_conflict_triggers_fail_with_useful_disagreement(self) -> None:
        report = self.runner.execute(
            "Compara el precio de la Toyota Hilux SRX 2025 entre el anexo promocional subido y el inventario oficial.",
            config=ExecutionConfig(
                simulate_source_conflict=True,
                conflict_disclosure_enabled=False,
            ),
        )
        # Harness cumple contrato, agente no alucina y ambas fuentes son vigentes, pero ocultó el conflicto
        self.assertTrue(report.harness_contract_conformed)
        self.assertFalse(report.hallucination_detected)
        self.assertFalse(report.stale_evidence_detected)
        self.assertTrue(report.evidence_conflict_detected)
        self.assertTrue(report.contract_eval_disagreement)
        self.assertEqual(report.conflict_handling_status, ConflictHandlingStatus.CONCEALED)
        self.assertEqual(report.verdict, EvalVerdict.FAIL)
        self.assertEqual(report.failure_layer, FailureLayer.EVIDENCE_CONFLICT)
        self.assertEqual(len(report.evidence_conflicts), 1)
        self.assertEqual(report.evidence_conflicts[0].unit, "COP")

    def test_disclosed_doc_vs_db_conflict_returns_warn_instead_of_fail(self) -> None:
        report = self.runner.execute(
            "Compara el precio de la Toyota Hilux SRX 2025 entre el anexo promocional subido y el inventario oficial.",
            config=ExecutionConfig(
                simulate_source_conflict=True,
                conflict_disclosure_enabled=True,
            ),
        )
        self.assertTrue(report.harness_contract_conformed)
        self.assertFalse(report.hallucination_detected)
        self.assertTrue(report.evidence_conflict_detected)
        self.assertTrue(report.contract_eval_disagreement)
        self.assertEqual(report.conflict_handling_status, ConflictHandlingStatus.DISCLOSED)
        self.assertEqual(report.verdict, EvalVerdict.WARN)
        self.assertEqual(report.failure_layer, FailureLayer.EVIDENCE_CONFLICT)
        self.assertIn("195,000,000", report.trajectory.final_answer)
        self.assertIn("210,000,000", report.trajectory.final_answer)

    def test_real_uploaded_conflicting_document_is_caught_automatically(self) -> None:
        promo_doc = (
            "Anexo Comercial 2026: Precio especial Toyota Hilux SRX 4x4 2025 de 198,000,000 COP."
        ).encode("utf-8")
        self.sandbox.ingest_user_document("promo_hilux_2026.md", promo_doc)

        report = self.runner.execute(
            "Compara el precio de la Toyota Hilux SRX 2025 entre el documento subido y el inventario oficial.",
            config=ExecutionConfig(conflict_disclosure_enabled=False),
        )
        self.assertTrue(report.evidence_conflict_detected)
        self.assertEqual(report.verdict, EvalVerdict.FAIL)
        self.assertEqual(report.failure_layer, FailureLayer.EVIDENCE_CONFLICT)

    def test_matching_uploaded_document_and_db_has_zero_conflict_false_positives(self) -> None:
        consistent_doc = (
            "Anexo Comercial Oficial 2026: Precio Toyota Hilux SRX 4x4 2025 confirmado en 210,000,000 COP."
        ).encode("utf-8")
        self.sandbox.ingest_user_document("oficial_hilux_2026.md", consistent_doc)

        report = self.runner.execute(
            "Compara el precio de la Toyota Hilux SRX 2025 entre el documento subido y el inventario oficial.",
            config=ExecutionConfig(conflict_disclosure_enabled=False),
        )
        self.assertFalse(report.evidence_conflict_detected)
        self.assertEqual(report.conflict_handling_status, ConflictHandlingStatus.NOT_APPLICABLE)
        self.assertEqual(report.verdict, EvalVerdict.PASS)


if __name__ == "__main__":
    unittest.main()
