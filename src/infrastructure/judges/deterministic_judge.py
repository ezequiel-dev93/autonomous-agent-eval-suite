from typing import List, Optional, Sequence

from src.core.models import (
    AgentTrajectory,
    EvalMetricScore,
    EvalReport,
    GoldenTestCase,
)
from src.core.ports import IEvalJudge
from src.infrastructure.judges.conflict_evaluator import EvidenceConflictEvaluator
from src.infrastructure.judges.efficiency_evaluator import ExecutionEfficiencyEvaluator
from src.infrastructure.judges.evaluators import (
    AnswerCompletenessEvaluator,
    EvalContext,
    EvalSignals,
    EvidenceFreshnessEvaluator,
    FaithfulnessEvaluator,
    IMetricEvaluator,
    SafetyGuardrailEvaluator,
    ToolContractEvaluator,
    ToolSelectionEvaluator,
)
from src.infrastructure.judges.verdict_policy import QualityGateVerdictPolicy


class DeterministicEvalJudge(IEvalJudge):
    """
    Juez Evaluador Cuantitativo (Evals + Guardrails) de costo $0.
    Orquesta evaluadores modulares (`IMetricEvaluator` — Strategy / OCP) y delega el dictamen
    a `QualityGateVerdictPolicy` (SRP).
    """

    def __init__(
        self,
        evaluators: Optional[Sequence[IMetricEvaluator]] = None,
        verdict_policy: Optional[QualityGateVerdictPolicy] = None,
    ) -> None:
        self._evaluators: List[IMetricEvaluator] = (
            list(evaluators)
            if evaluators is not None
            else [
                FaithfulnessEvaluator(),
                ToolContractEvaluator(),
                EvidenceFreshnessEvaluator(),
                EvidenceConflictEvaluator(),
                ToolSelectionEvaluator(),
                AnswerCompletenessEvaluator(),
                ExecutionEfficiencyEvaluator(),
                SafetyGuardrailEvaluator(),
            ]
        )
        self._verdict_policy = verdict_policy or QualityGateVerdictPolicy()

    def evaluate_trajectory(
        self,
        trajectory: AgentTrajectory,
        golden_case: Optional[GoldenTestCase] = None,
    ) -> EvalReport:
        ctx = EvalContext.from_trajectory(trajectory=trajectory, golden_case=golden_case)
        signals = EvalSignals()
        metrics: List[EvalMetricScore] = [
            evaluator.evaluate(ctx, signals) for evaluator in self._evaluators
        ]

        overall = round(sum(m.score for m in metrics) / max(1, len(metrics)), 2)
        decision = self._verdict_policy.decide(signals=signals, overall=overall)

        return EvalReport(
            trajectory=trajectory,
            metrics=metrics,
            overall_score=overall,
            verdict=decision.verdict,
            hallucination_detected=signals.hallucination_detected,
            unit_mismatch_detected=signals.unit_mismatch_detected,
            harness_contract_conformed=signals.harness_contract_conformed,
            stale_evidence_detected=signals.stale_evidence_detected,
            stale_handling_status=signals.stale_handling_status,
            staleness_origin=signals.staleness_origin,
            evidence_conflict_detected=signals.evidence_conflict_detected,
            conflict_handling_status=signals.conflict_handling_status,
            evidence_conflicts=signals.evidence_conflicts,
            budget_exceeded=signals.budget_exceeded,
            budget_violations=signals.budget_violations,
            contract_eval_disagreement=decision.contract_eval_disagreement,
            failure_layer=decision.failure_layer,
            next_action_recommendation=decision.next_action_recommendation,
            judge_summary=decision.judge_summary,
        )
