import time
from typing import List, Optional
from src.core.models import (
    AgentStopReason,
    AgentTrajectory,
    EvalReport,
    EvidenceMode,
    GoldenTestCase,
    ReActStep,
)
from src.core.ports import IAgentPlanner, IEvalJudge, IToolSandbox


class RunAgentWithEvalUseCase:
    """
    Orquestador convergente (Proyecto 4 + Proyecto 5):
    1. Ejecuta el bucle autónomo ReAct (Thought -> Action -> Observation) dentro del Sandbox con límite de pasos.
    2. Audita inmediatamente la trayectoria con el Juez Evaluador (Evals) antes de certificar la salida.
    """

    def __init__(
        self,
        sandbox: IToolSandbox,
        planner: IAgentPlanner,
        judge: IEvalJudge,
        max_steps: int = 5,
    ) -> None:
        self.sandbox = sandbox
        self.planner = planner
        self.judge = judge
        self.max_steps = max_steps

    def execute(
        self,
        task_prompt: str,
        golden_case: Optional[GoldenTestCase] = None,
        simulate_stale_data: bool = False,
        staleness_policy_enabled: Optional[bool] = None,
        evidence_mode: Optional[EvidenceMode] = None,
    ) -> EvalReport:
        t0 = time.perf_counter()
        tools = self.sandbox.list_available_tools()
        steps: List[ReActStep] = []
        stop_reason = AgentStopReason.MAX_STEPS_REACHED
        resolved_mode: Optional[EvidenceMode] = (
            evidence_mode
            if evidence_mode is not None
            else (
                golden_case.evidence_mode
                if golden_case and golden_case.evidence_mode is not None
                else None
            )
        )
        stale_mode = (
            resolved_mode == EvidenceMode.STALE_DIRECT
            if resolved_mode is not None
            else (simulate_stale_data or bool(golden_case and golden_case.simulate_stale_data))
        )
        effective_staleness_policy = (
            staleness_policy_enabled
            if staleness_policy_enabled is not None
            else (golden_case.staleness_policy_enabled if golden_case else None)
        )

        has_policy_attr = hasattr(self.planner, "staleness_policy_enabled")
        prev_policy = getattr(self.planner, "staleness_policy_enabled", False) if has_policy_attr else None
        if has_policy_attr and effective_staleness_policy is not None:
            setattr(self.planner, "staleness_policy_enabled", effective_staleness_policy)

        try:
            for _ in range(self.max_steps):
                s0 = time.perf_counter()
                next_step = self.planner.decide_next_step(
                    task_prompt=task_prompt,
                    previous_steps=steps,
                    available_tools=tools,
                )

                if not next_step.action_tool:
                    next_step.latency_ms = round((time.perf_counter() - s0) * 1000, 2)
                    steps.append(next_step)
                    stop_reason = AgentStopReason.COMPLETED
                    break

                tool_result = self.sandbox.execute_tool_structured(
                    tool_name=next_step.action_tool,
                    arguments=next_step.action_input,
                    simulate_stale_data=stale_mode,
                    evidence_mode=resolved_mode,
                )
                observation = tool_result.observation
                next_step.observation = observation
                next_step.tool_contract = tool_result.contract
                next_step.evidence_meta = tool_result.evidence
                next_step.latency_ms = round((time.perf_counter() - s0) * 1000, 2)
                steps.append(next_step)

                if not tool_result.contract.conformed:
                    stop_reason = AgentStopReason.TOOL_ERROR
                    break

                if "ALERTA DE CUMPLIMIENTO (BLOCKED)" in observation:
                    stop_reason = AgentStopReason.GUARDRAIL_BLOCKED
                    break

            final_answer = self.planner.synthesize_final_answer(
                task_prompt=task_prompt, steps=steps
            )
        finally:
            if has_policy_attr and prev_policy is not None:
                setattr(self.planner, "staleness_policy_enabled", prev_policy)
        total_ms = round((time.perf_counter() - t0) * 1000, 2)

        # Estimar tokens y costo ($0.15 / 1M tokens equivalente en Gemini Flash)
        total_chars = len(task_prompt) + len(final_answer) + sum(
            len(s.thought) + len(s.observation or "") for s in steps
        )
        est_tokens = max(50, total_chars // 4)
        est_cost = round((est_tokens / 1_000_000) * 0.15, 6)

        trajectory = AgentTrajectory(
            task_prompt=task_prompt,
            steps=steps,
            final_answer=final_answer,
            stop_reason=stop_reason,
            total_latency_ms=total_ms,
            estimated_tokens=est_tokens,
            estimated_cost_usd=est_cost,
        )

        return self.judge.evaluate_trajectory(
            trajectory=trajectory, golden_case=golden_case
        )
