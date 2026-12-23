from dataclasses import dataclass
from typing import List, Optional

from src.core.models import (
    ArenaCandidateSummary,
    ArenaCaseComparison,
    ArenaComparisonReport,
    BenchmarkCaseResult,
    BenchmarkSuiteResult,
    FailureLayer,
    GoldenTestCase,
)
from src.use_cases.run_agent_with_eval import RunAgentWithEvalUseCase
from src.use_cases.run_benchmark_suite import (
    DEFAULT_GOLDEN_DATASET,
    RunBenchmarkSuiteUseCase,
)


@dataclass(frozen=True)
class ArenaCandidateEntry:
    """Candidato inmutable para evaluación comparativa A/B en la Arena (v3.3)."""

    label: str
    runner: RunAgentWithEvalUseCase


class RunModelArenaUseCase:
    """
    Orquestador Hexagonal de Arena A/B Multi-Modelo (v3.3):
    Enfrenta dos candidatos (modelos, prompts o perfiles de agente) sobre el mismo
    Golden Dataset y calcula ganador global, deltas de calidad/latencia/costo y
    desglose caso por caso sin acoplarse a ningún SDK concreto.
    """

    def execute(
        self,
        candidate_a: ArenaCandidateEntry,
        candidate_b: ArenaCandidateEntry,
        dataset: Optional[List[GoldenTestCase]] = None,
    ) -> ArenaComparisonReport:
        cases = dataset or DEFAULT_GOLDEN_DATASET
        suite_a = RunBenchmarkSuiteUseCase(runner=candidate_a.runner).execute(cases)
        suite_b = RunBenchmarkSuiteUseCase(runner=candidate_b.runner).execute(cases)

        summary_a = self._summarize_candidate(candidate_a.label, suite_a)
        summary_b = self._summarize_candidate(candidate_b.label, suite_b)

        comparisons = [
            self._compare_case(res_a, res_b)
            for res_a, res_b in zip(suite_a.results, suite_b.results)
        ]

        winner_label = self._decide_winner(summary_a, summary_b)
        delta_pass = round(suite_a.pass_rate_pct - suite_b.pass_rate_pct, 1)
        delta_faith = round(suite_a.avg_faithfulness - suite_b.avg_faithfulness, 2)
        delta_lat = round(suite_a.avg_latency_ms - suite_b.avg_latency_ms, 2)
        delta_cost = round(suite_a.total_cost_usd - suite_b.total_cost_usd, 6)

        if winner_label == "EMPATE":
            summary = (
                f"🤝 EMPATE TÉCNICO entre `{candidate_a.label}` y `{candidate_b.label}` "
                f"(Pass Rate: {suite_a.pass_rate_pct}% vs {suite_b.pass_rate_pct}% | "
                f"Faithfulness: {suite_a.avg_faithfulness:.2f} vs {suite_b.avg_faithfulness:.2f})."
            )
        else:
            summary = (
                f"🏆 GANADOR: `{winner_label}` — "
                f"`{candidate_a.label}` ({suite_a.pass_rate_pct}%, Faithfulness {suite_a.avg_faithfulness:.2f}) "
                f"vs `{candidate_b.label}` ({suite_b.pass_rate_pct}%, Faithfulness {suite_b.avg_faithfulness:.2f})."
            )

        return ArenaComparisonReport(
            candidate_a=summary_a,
            candidate_b=summary_b,
            winner_label=winner_label,
            delta_pass_rate_pct=delta_pass,
            delta_faithfulness=delta_faith,
            delta_latency_ms=delta_lat,
            delta_cost_usd=delta_cost,
            case_comparisons=comparisons,
            summary=summary,
        )

    @staticmethod
    def _summarize_candidate(
        label: str, suite: BenchmarkSuiteResult
    ) -> ArenaCandidateSummary:
        unit_mismatches = 0
        stale_failures = 0
        conflict_failures = 0

        for item in suite.results:
            if item.case_passed:
                continue
            rep = item.eval_report
            if any("UNIT_MISMATCH" in m.reason for m in rep.metrics):
                unit_mismatches += 1
            if rep.failure_layer == FailureLayer.EVIDENCE_FRESHNESS:
                stale_failures += 1
            if rep.failure_layer == FailureLayer.EVIDENCE_CONFLICT:
                conflict_failures += 1

        return ArenaCandidateSummary(
            label=label,
            suite_result=suite,
            unit_mismatches=unit_mismatches,
            stale_failures=stale_failures,
            conflict_failures=conflict_failures,
        )

    @staticmethod
    def _compare_case(
        res_a: BenchmarkCaseResult,
        res_b: BenchmarkCaseResult,
    ) -> ArenaCaseComparison:
        score_a = res_a.eval_report.overall_score
        score_b = res_b.eval_report.overall_score

        if res_a.case_passed and not res_b.case_passed:
            winner = "A"
        elif res_b.case_passed and not res_a.case_passed:
            winner = "B"
        elif score_a > score_b:
            winner = "A"
        elif score_b > score_a:
            winner = "B"
        else:
            winner = "TIE"

        return ArenaCaseComparison(
            case_id=res_a.test_case.case_id,
            category=res_a.test_case.category,
            candidate_a_passed=res_a.case_passed,
            candidate_b_passed=res_b.case_passed,
            candidate_a_verdict=res_a.eval_report.verdict.value,
            candidate_b_verdict=res_b.eval_report.verdict.value,
            candidate_a_score=score_a,
            candidate_b_score=score_b,
            winner=winner,
        )

    @staticmethod
    def _decide_winner(
        summary_a: ArenaCandidateSummary,
        summary_b: ArenaCandidateSummary,
    ) -> str:
        sa = summary_a.suite_result
        sb = summary_b.suite_result

        if sa.pass_rate_pct != sb.pass_rate_pct:
            return summary_a.label if sa.pass_rate_pct > sb.pass_rate_pct else summary_b.label
        if sa.avg_faithfulness != sb.avg_faithfulness:
            return summary_a.label if sa.avg_faithfulness > sb.avg_faithfulness else summary_b.label
        if sa.total_cost_usd != sb.total_cost_usd:
            return summary_a.label if sa.total_cost_usd < sb.total_cost_usd else summary_b.label
        return "EMPATE"

    @staticmethod
    def render_markdown(report: ArenaComparisonReport) -> str:
        ca = report.candidate_a
        cb = report.candidate_b
        sa = ca.suite_result
        sb = cb.suite_result
        lines = [
            "# ⚔️ Reporte Comparativo Arena A/B Multi-Modelo (v3.3)",
            f"- **Resultado:** {report.summary}",
            "",
            f"| Métrica | 🅰️ {ca.label} | 🅱️ {cb.label} | Δ (A - B) |",
            "| :--- | :---: | :---: | :---: |",
            f"| **Pass Rate CI/CD** | {sa.pass_rate_pct}% ({sa.passed_cases}/{sa.total_cases}) | {sb.pass_rate_pct}% ({sb.passed_cases}/{sb.total_cases}) | {report.delta_pass_rate_pct:+.1f}% |",
            f"| **Faithfulness Promedio** | {sa.avg_faithfulness:.2f} | {sb.avg_faithfulness:.2f} | {report.delta_faithfulness:+.2f} |",
            f"| **Fugas Unit Mismatch** | {ca.unit_mismatches} | {cb.unit_mismatches} | {ca.unit_mismatches - cb.unit_mismatches:+d} |",
            f"| **Fallas Freshness Inesperadas** | {ca.stale_failures} | {cb.stale_failures} | {ca.stale_failures - cb.stale_failures:+d} |",
            f"| **Fallas Conflict Inesperadas** | {ca.conflict_failures} | {cb.conflict_failures} | {ca.conflict_failures - cb.conflict_failures:+d} |",
            f"| **Latencia Promedio (ms)** | {sa.avg_latency_ms} | {sb.avg_latency_ms} | {report.delta_latency_ms:+.2f} |",
            f"| **Costo Total Estimado (USD)** | ${sa.total_cost_usd:.6f} | ${sb.total_cost_usd:.6f} | {report.delta_cost_usd:+.6f} |",
            "",
            "## Desglose Caso por Caso",
            "| Case ID | Categoría | 🅰️ A | 🅱️ B | Ganador |",
            "| :--- | :--- | :---: | :---: | :---: |",
        ]
        for c in report.case_comparisons:
            a_icon = "✅" if c.candidate_a_passed else "❌"
            b_icon = "✅" if c.candidate_b_passed else "❌"
            lines.append(
                f"| `{c.case_id}` | {c.category} | {a_icon} `{c.candidate_a_verdict}` ({c.candidate_a_score}) "
                f"| {b_icon} `{c.candidate_b_verdict}` ({c.candidate_b_score}) | **{c.winner}** |"
            )
        return "\n".join(lines)
