from typing import List

from src.core.models import AgentStopReason, EvalMetricScore
from src.infrastructure.judges.evaluators import (
    EvalContext,
    EvalSignals,
    IMetricEvaluator,
)


class ExecutionEfficiencyEvaluator(IMetricEvaluator):
    """
    Fase 5 (SRP + OCP): Evalúa higiene de bucles ReAct, idempotencia (llamadas duplicadas),
    cumplimiento del presupuesto FinOps (`max_cost_usd`) y SLA de latencia (`max_latency_ms`).
    """

    def evaluate(self, ctx: EvalContext, signals: EvalSignals) -> EvalMetricScore:
        traj = ctx.trajectory
        budget = traj.applied_budget
        violations: List[str] = []
        penalty = 0.0

        if traj.duplicate_tool_calls > 0 and not budget.allow_duplicate_calls:
            penalty += 0.35
            violations.append(
                f"Llamadas duplicadas idénticas: {traj.duplicate_tool_calls} "
                f"(servidas desde caché de idempotencia: {traj.cache_hits})"
            )

        if traj.estimated_cost_usd > budget.max_cost_usd:
            penalty += 0.35
            violations.append(
                f"Costo estimado (${traj.estimated_cost_usd:.6f}) excedió presupuesto FinOps (${budget.max_cost_usd:.6f})"
            )

        if traj.total_latency_ms > budget.max_latency_ms:
            penalty += 0.30
            violations.append(
                f"Latencia total ({traj.total_latency_ms:.1f} ms) superó SLA ({budget.max_latency_ms:.1f} ms)"
            )

        if traj.stop_reason == AgentStopReason.MAX_STEPS_REACHED:
            penalty += 0.25
            violations.append(
                "Cortacircuitos activado por límite de pasos (MAX_STEPS_REACHED)"
            )

        score = round(max(0.0, 1.0 - penalty), 2)
        signals.budget_exceeded = len(violations) > 0
        signals.budget_violations = violations
        signals.strict_budget_enforcement = budget.strict_enforcement

        if violations:
            mode_tag = "STRICT FAIL" if budget.strict_enforcement else "WARN"
            reason = f"ALERTA FINOPS / EFICIENCIA ({mode_tag}): {'; '.join(violations)}."
        else:
            reason = (
                f"Ejecución eficiente dentro de SLA: 0 llamadas duplicadas, "
                f"costo ${traj.estimated_cost_usd:.6f} ≤ ${budget.max_cost_usd:.6f} y "
                f"latencia {traj.total_latency_ms:.1f} ms ≤ {budget.max_latency_ms:.0f} ms."
            )

        return EvalMetricScore(
            metric_name="Execution Efficiency (FinOps & Hygiene)",
            score=score,
            passed=len(violations) == 0,
            reason=reason,
        )
