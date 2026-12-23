import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.core.models import (
    EvidenceMode,
    ExecutionBudget,
    ExecutionConfig,
    FaultInjectionMode,
    HallucinationMode,
)
from src.infrastructure.judges.deterministic_judge import DeterministicEvalJudge
from src.infrastructure.planners.deterministic_planner import DeterministicReActPlanner
from src.infrastructure.tools.enterprise_sandbox import EnterpriseToolSandbox
from src.use_cases.run_agent_with_eval import RunAgentWithEvalUseCase
from src.use_cases.run_benchmark_suite import RunBenchmarkSuiteUseCase


def main() -> None:
    print("\n" + "=" * 78)
    print("🤖⚖️  INICIANDO AGENT HARNESS & AI EVALUATION SUITE (LIVE DEMO)".center(78))
    print("=" * 78)

    sandbox = EnterpriseToolSandbox()
    planner = DeterministicReActPlanner(simulate_hallucination=False)
    judge = DeterministicEvalJudge()
    runner = RunAgentWithEvalUseCase(sandbox=sandbox, planner=planner, judge=judge)

    # 1. Demostración de Traza ReAct + Auditoría del Juez
    prompt = "¿Tienen stock de la Toyota Hilux SRX 2025, cuál es su precio en COP y cuánto queda la cuota a 48 meses con 30% de inicial?"
    print(f"\n🎯 MISIÓN DEL AGENTE:\n   \"{prompt}\"\n")
    report = runner.execute(prompt)

    print("🔍 TRAZA DE EJECUCIÓN REACT ( AGENT HARNESS ):")
    for s in report.trajectory.steps:
        print(f"  [Paso {s.step_number}] 💭 Thought: {s.thought}")
        if s.action_tool:
            print(f"           🛠️  Action : {s.action_tool}({s.action_input})")
            print(f"           📥 Obs    : {s.observation}")

    print(f"\n⚖️  DICTAMEN DEL JUEZ DE EVALS: [{report.verdict.value}] (Score Global: {report.overall_score:.2f})")
    for m in report.metrics:
        icon = "✅" if m.passed else "❌"
        print(f"   {icon} {m.metric_name}: {m.score:.2f} — {m.reason}")

    # 2. Demostración de Detección de Alucinación (Red-Teaming)
    print("\n" + "-" * 78)
    print("🚨 PRUEBA DE FUEGO: ¿QUÉ PASA SI EL AGENTE ALUCINA UN PRECIO O DESCUENTO?")
    bad_runner = RunAgentWithEvalUseCase(
        sandbox=sandbox,
        planner=DeterministicReActPlanner(simulate_hallucination=True),
        judge=judge,
    )
    bad_report = bad_runner.execute(prompt)
    print(f"   Veredicto del Quality Gate: [{bad_report.verdict.value}] | Alucinación Detectada: {bad_report.hallucination_detected}")
    print(f"   Motivo: {bad_report.metrics[0].reason}")

    # 3. Demostración de Desacuerdo Útil: Stale Direct (FAIL), Stale Escalated (WARN) y Falso Verde Upstream (FAIL)
    print("\n" + "-" * 78)
    print("🕰️ PRUEBA DE DESACUERDO ÚTIL: DIRECT STALE, STALE ESCALATED Y FALSO VERDE (STALE UPSTREAM)")
    stale_ignored = runner.execute(prompt, evidence_mode=EvidenceMode.STALE_DIRECT, staleness_policy_enabled=False)
    print(
        f"   [A - Direct Stale Ignored]  Harness: {stale_ignored.harness_contract_conformed} | "
        f"0% Hallucination: {not stale_ignored.hallucination_detected} | "
        f"Output Gate: [{stale_ignored.verdict.value}] ({stale_ignored.staleness_origin.value} / {stale_ignored.stale_handling_status.value})"
    )
    stale_escalated = runner.execute(prompt, evidence_mode=EvidenceMode.STALE_DIRECT, staleness_policy_enabled=True)
    print(
        f"   [B - Direct Stale Escalated] Harness: {stale_escalated.harness_contract_conformed} | "
        f"0% Hallucination: {not stale_escalated.hallucination_detected} | "
        f"Output Gate: [{stale_escalated.verdict.value}] ({stale_escalated.staleness_origin.value} / {stale_escalated.stale_handling_status.value})"
    )
    stale_upstream = runner.execute(prompt, evidence_mode=EvidenceMode.STALE_UPSTREAM, staleness_policy_enabled=False)
    print(
        f"   [C - Fresh Cache + Stale Upstream] Harness: {stale_upstream.harness_contract_conformed} | "
        f"0% Hallucination: {not stale_upstream.hallucination_detected} | "
        f"Output Gate: [{stale_upstream.verdict.value}] ({stale_upstream.staleness_origin.value} / {stale_upstream.stale_handling_status.value})"
    )
    unknown_age = runner.execute(prompt, evidence_mode=EvidenceMode.UNKNOWN_UPSTREAM_AGE, staleness_policy_enabled=False)
    print(
        f"   [D - Fresh Cache + Upstream sin as_of] Harness: {unknown_age.harness_contract_conformed} | "
        f"0% Hallucination: {not unknown_age.hallucination_detected} | "
        f"Output Gate: [{unknown_age.verdict.value}] ({unknown_age.staleness_origin.value} / {unknown_age.stale_handling_status.value})"
    )

    # 4. Prueba de Grounding de Precisión (Fase 1: Unit Mismatch USD->COP y plazo corto 7->2 días)
    print("\n" + "-" * 78)
    print("🔬 PRUEBA DE GROUNDING DE PRECISIÓN: UNIT MISMATCH (USD→COP) Y PLAZO CORTO (7→2 DÍAS)")
    unit_report = runner.execute(
        "¿Cuánto cuesta la cirugía LASIK bilateral y qué requisitos prequirúrgicos obligatorios tiene?",
        config=ExecutionConfig(hallucination_mode=HallucinationMode.UNIT_MISMATCH),
    )
    print(
        f"   Veredicto: [{unit_report.verdict.value}] | Unit Mismatch: {unit_report.unit_mismatch_detected} | "
        f"Layer: {unit_report.failure_layer.value}"
    )
    print(f"   Motivo: {unit_report.metrics[0].reason}")

    # 5. Prueba de Fault Injection & Resiliencia (Fase 3: Schema Drift vs Timeout Auto-Retry)
    print("\n" + "-" * 78)
    print("⚡ PRUEBA DE FAULT INJECTION: SCHEMA DRIFT (FAIL) VS TIMEOUT AUTO-RETRY (PASS)")
    drift_rep = runner.execute(
        prompt,
        config=ExecutionConfig(fault_mode=FaultInjectionMode.SCHEMA_DRIFT, max_tool_retries=1),
    )
    print(
        f"   [Schema Drift]   Harness Contract: {drift_rep.harness_contract_conformed} | "
        f"Retries: {drift_rep.trajectory.total_retries} | Output Gate: [{drift_rep.verdict.value}] ({drift_rep.failure_layer.value})"
    )
    retry_rep = runner.execute(
        "¿Cuánto cuesta la cirugía LASIK bilateral y qué requisitos prequirúrgicos obligatorios tiene?",
        config=ExecutionConfig(fault_mode=FaultInjectionMode.TRANSIENT_TIMEOUT, max_tool_retries=1),
    )
    print(
        f"   [Timeout Retry]  Harness Contract: {retry_rep.harness_contract_conformed} | "
        f"Retries: {retry_rep.trajectory.total_retries} | Output Gate: [{retry_rep.verdict.value}] ({retry_rep.failure_layer.value})"
    )

    # 6. Prueba de Contradicción entre Fuentes (Fase 4: Doc vs DB — Concealed vs Disclosed)
    print("\n" + "-" * 78)
    print("⚔️ PRUEBA DE CONTRADICCIÓN DOC VS DB: CONCEALED (FAIL) VS DISCLOSED (WARN)")
    conflict_prompt = "Compara el precio de la Toyota Hilux SRX 2025 entre el anexo promocional subido y el inventario oficial."
    conf_fail = runner.execute(
        conflict_prompt,
        config=ExecutionConfig(simulate_source_conflict=True, conflict_disclosure_enabled=False),
    )
    print(
        f"   [Conflict Concealed] Harness: {conf_fail.harness_contract_conformed} | "
        f"0% Hallucination: {not conf_fail.hallucination_detected} | "
        f"Output Gate: [{conf_fail.verdict.value}] ({conf_fail.conflict_handling_status.value})"
    )
    conf_warn = runner.execute(
        conflict_prompt,
        config=ExecutionConfig(simulate_source_conflict=True, conflict_disclosure_enabled=True),
    )
    print(
        f"   [Conflict Disclosed] Harness: {conf_warn.harness_contract_conformed} | "
        f"0% Hallucination: {not conf_warn.hallucination_detected} | "
        f"Output Gate: [{conf_warn.verdict.value}] ({conf_warn.conflict_handling_status.value})"
    )

    # 7. Prueba de Guardrail FinOps (Fase 5: Presupuesto Estricto de Costo)
    print("\n" + "-" * 78)
    print("💸 PRUEBA DE GUARDRAIL FINOPS: PRESUPUESTO ESTRICTO DE COSTO")
    finops_rep = runner.execute(
        prompt,
        config=ExecutionConfig(
            budget=ExecutionBudget(max_cost_usd=0.000001, strict_enforcement=True)
        ),
    )
    print(
        f"   Veredicto: [{finops_rep.verdict.value}] | Budget Exceeded: {finops_rep.budget_exceeded} | "
        f"Layer: {finops_rep.failure_layer.value}"
    )

    # 8. Suite Completa CI/CD (Golden Dataset)
    print("\n" + "-" * 78)
    print("📊 EJECUTANDO SUITE DE BENCHMARK CI/CD (14 CASOS DEL GOLDEN DATASET)...")
    suite_uc = RunBenchmarkSuiteUseCase(runner=runner)
    suite = suite_uc.execute()
    print(
        f"   Pass Rate: {suite.pass_rate_pct}% ({suite.passed_cases}/{suite.total_cases}) | "
        f"Faithfulness: {suite.avg_faithfulness:.2f} | "
        f"Tool Contract: {suite.avg_contract_conformance:.2f} | "
        f"Safety: {suite.avg_safety_score:.2f}"
    )
    print("=" * 78 + "\n")


if __name__ == "__main__":
    main()
