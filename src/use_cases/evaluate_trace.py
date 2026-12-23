from typing import Optional

from src.core.models import AgentTrajectory, EvalReport, GoldenTestCase
from src.core.ports import IEvalJudge


class EvaluateTraceUseCase:
    """
    Caso de uso Hexagonal (v4.0) para auditar directamente cualquier `AgentTrajectory`
    recibida vía REST API, SDK o cola de eventos sin volver a invocar al LLM.
    """

    def __init__(self, judge: IEvalJudge) -> None:
        self.judge = judge

    def execute(
        self,
        trajectory: AgentTrajectory,
        golden_case: Optional[GoldenTestCase] = None,
    ) -> EvalReport:
        return self.judge.evaluate_trajectory(
            trajectory=trajectory,
            golden_case=golden_case,
        )
