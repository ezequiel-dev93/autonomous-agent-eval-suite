import time
from typing import List, Optional

from src.core.models import (
    AgentStopReason,
    AgentTrajectory,
    EvalReport,
    EvidenceMode,
    ExecutionConfig,
    GoldenTestCase,
    ReActStep,
)
from src.core.ports import IAgentPlanner, IEvalJudge, IToolSandbox


class RunAgentWithEvalUseCase:
    """
    Orquestador convergente:
    1. Ejecuta el bucle autónomo ReAct (Thought -> Action -> Observation) dentro del Sandbox con límite de pasos.
    2. Propaga `ExecutionConfig` de forma inmutable (sin mutar estado en los adaptadores).
    3. Audita inmediatamente la trayectoria con el Juez Evaluador (Evals) antes de certificar la salida.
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
        config: Optional[ExecutionConfig] = None,
    ) -> EvalReport:
        t0 = time.perf_counter()
        resolved_config = self._resolve_config(
            config=config,
            golden_case=golden_case,
            simulate_stale_data=simulate_stale_data,
            staleness_policy_enabled=staleness_policy_enabled,
            evidence_mode=evidence_mode,
        )
        resolved_mode = resolved_config.resolved_evidence_mode()
        stale_mode = resolved_mode == EvidenceMode.STALE_DIRECT

        tools = self.sandbox.list_available_tools()
        steps: List[ReActStep] = []
        stop_reason = AgentStopReason.MAX_STEPS_REACHED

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

        final_answer = self.planner.synthesize_with_config(
            task_prompt=task_prompt,
            steps=steps,
            config=resolved_config,
        )
        total_ms = round((time.perf_counter() - t0) * 1000, 2)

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

    @staticmethod
    def _resolve_config(
        config: Optional[ExecutionConfig],
        golden_case: Optional[GoldenTestCase],
        simulate_stale_data: bool,
        staleness_policy_enabled: Optional[bool],
        evidence_mode: Optional[EvidenceMode],
    ) -> ExecutionConfig:
        if config is not None:
            return config

        resolved_mode = (
            evidence_mode
            if evidence_mode is not None
            else (
                golden_case.evidence_mode
                if golden_case and golden_case.evidence_mode is not None
                else None
            )
        )
        resolved_stale = simulate_stale_data or bool(
            golden_case and golden_case.simulate_stale_data
        )
        resolved_policy = (
            staleness_policy_enabled
            if staleness_policy_enabled is not None
            else (golden_case.staleness_policy_enabled if golden_case else None)
        )
        resolved_hallucination = (
            golden_case.hallucination_mode
            if golden_case and golden_case.hallucination_mode is not None
            else None
        )
        return ExecutionConfig(
            evidence_mode=resolved_mode,
            simulate_stale_data=resolved_stale,
            staleness_policy_enabled=resolved_policy,
            hallucination_mode=resolved_hallucination,
        )
