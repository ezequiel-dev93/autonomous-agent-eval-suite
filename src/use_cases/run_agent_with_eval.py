import json
import time
from typing import Any, Dict, List, Optional, Tuple

from src.core.models import (
    AgentStopReason,
    AgentTrajectory,
    EvalReport,
    EvidenceMode,
    ExecutionBudget,
    ExecutionConfig,
    FaultInjectionMode,
    GoldenTestCase,
    ReActStep,
    ToolExecutionResult,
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
        call_cache: Dict[str, ToolExecutionResult] = {}
        stop_reason = AgentStopReason.MAX_STEPS_REACHED
        effective_max_steps = resolved_config.budget.max_steps or self.max_steps

        for _ in range(effective_max_steps):
            s0 = time.perf_counter()
            next_step = self.planner.decide_next_step_with_config(
                task_prompt=task_prompt,
                previous_steps=steps,
                available_tools=tools,
                config=resolved_config,
            )

            if not next_step.action_tool:
                next_step.latency_ms = round((time.perf_counter() - s0) * 1000, 2)
                steps.append(next_step)
                stop_reason = AgentStopReason.COMPLETED
                break

            call_key = self._tool_call_signature(
                next_step.action_tool, next_step.action_input
            )
            is_duplicate = call_key in call_cache
            if is_duplicate and resolved_config.budget.cache_duplicate_calls:
                tool_result = call_cache[call_key]
                retries_used = 0
                next_step.was_duplicate_call = True
                next_step.served_from_idempotency_cache = True
            else:
                tool_result, retries_used = self._execute_tool_with_retry(
                    tool_name=next_step.action_tool,
                    arguments=next_step.action_input,
                    stale_mode=stale_mode,
                    resolved_mode=resolved_mode,
                    fault_mode=resolved_config.fault_mode,
                    max_retries=resolved_config.max_tool_retries,
                    simulate_source_conflict=resolved_config.simulate_source_conflict,
                )
                if is_duplicate:
                    next_step.was_duplicate_call = True
                elif tool_result.contract.conformed:
                    call_cache[call_key] = tool_result

            observation = tool_result.observation
            next_step.observation = observation
            next_step.tool_contract = tool_result.contract
            next_step.evidence_meta = tool_result.evidence
            next_step.retries_used = retries_used
            next_step.recovered_after_retry = (
                retries_used > 0 and tool_result.contract.conformed
            )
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
        total_retries = sum(s.retries_used for s in steps)
        duplicate_calls = sum(1 for s in steps if s.was_duplicate_call)
        cache_hits = sum(1 for s in steps if s.served_from_idempotency_cache)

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
            total_retries=total_retries,
            duplicate_tool_calls=duplicate_calls,
            cache_hits=cache_hits,
            applied_budget=resolved_config.budget,
            estimated_tokens=est_tokens,
            estimated_cost_usd=est_cost,
        )

        return self.judge.evaluate_trajectory(
            trajectory=trajectory, golden_case=golden_case
        )

    @staticmethod
    def _tool_call_signature(tool_name: str, arguments: Dict[str, Any]) -> str:
        normalized_args = json.dumps(arguments or {}, sort_keys=True, ensure_ascii=False)
        return f"{tool_name.strip().lower()}::{normalized_args}"

    def _execute_tool_with_retry(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        stale_mode: bool,
        resolved_mode: Optional[EvidenceMode],
        fault_mode: FaultInjectionMode,
        max_retries: int,
        simulate_source_conflict: bool = False,
    ) -> Tuple[ToolExecutionResult, int]:
        max_attempts = 1 + max(0, max_retries)
        last_result: Optional[ToolExecutionResult] = None
        attempts_done = 0

        for attempt in range(1, max_attempts + 1):
            attempts_done = attempt
            result = self.sandbox.execute_tool_structured(
                tool_name=tool_name,
                arguments=arguments,
                simulate_stale_data=stale_mode,
                evidence_mode=resolved_mode,
                fault_mode=fault_mode,
                attempt=attempt,
                simulate_source_conflict=simulate_source_conflict,
            )
            last_result = result
            if result.contract.conformed or not result.contract.transient_error:
                break

        assert last_result is not None
        return last_result, max(0, attempts_done - 1)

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
        resolved_fault = (
            golden_case.fault_mode
            if golden_case is not None
            else FaultInjectionMode.NONE
        )
        resolved_retries = (
            golden_case.max_tool_retries if golden_case is not None else 1
        )
        resolved_conflict = bool(golden_case and golden_case.simulate_source_conflict)
        resolved_conflict_disclosure = (
            golden_case.conflict_disclosure_enabled if golden_case is not None else None
        )
        resolved_budget = (
            golden_case.budget
            if golden_case is not None and golden_case.budget is not None
            else ExecutionBudget()
        )
        return ExecutionConfig(
            evidence_mode=resolved_mode,
            simulate_stale_data=resolved_stale,
            staleness_policy_enabled=resolved_policy,
            hallucination_mode=resolved_hallucination,
            fault_mode=resolved_fault,
            max_tool_retries=resolved_retries,
            simulate_source_conflict=resolved_conflict,
            conflict_disclosure_enabled=resolved_conflict_disclosure,
            budget=resolved_budget,
        )
