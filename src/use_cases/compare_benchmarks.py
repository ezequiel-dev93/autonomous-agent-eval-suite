from typing import Dict, List

from src.core.models import (
    BenchmarkCaseDiff,
    BenchmarkCaseResult,
    BenchmarkComparisonReport,
    BenchmarkSuiteResult,
    CaseDiffStatus,
)


class CompareBenchmarksUseCase:
    """
    Caso de uso puro (Arquitectura Hexagonal + SRP):
    Compara una corrida `baseline` contra una `candidate` del Golden Dataset para detectar
    regresiones, mejoras y deltas cuantitativos en CI/CD y Streamlit Studio.
    """

    def execute(
        self,
        baseline: BenchmarkSuiteResult,
        candidate: BenchmarkSuiteResult,
        min_pass_rate_pct: float = 100.0,
    ) -> BenchmarkComparisonReport:
        base_map: Dict[str, BenchmarkCaseResult] = {
            r.test_case.case_id: r for r in baseline.results
        }
        cand_map: Dict[str, BenchmarkCaseResult] = {
            r.test_case.case_id: r for r in candidate.results
        }

        ordered_ids: List[str] = list(cand_map.keys()) + [
            cid for cid in base_map.keys() if cid not in cand_map
        ]

        case_diffs: List[BenchmarkCaseDiff] = [
            self._diff_case(cid, base_map.get(cid), cand_map.get(cid))
            for cid in ordered_ids
        ]
        regressions = [d for d in case_diffs if d.status == CaseDiffStatus.REGRESSION]
        improvements = [d for d in case_diffs if d.status == CaseDiffStatus.IMPROVEMENT]

        delta_pass = round(candidate.pass_rate_pct - baseline.pass_rate_pct, 1)
        gate_passed = (
            len(regressions) == 0 and candidate.pass_rate_pct >= min_pass_rate_pct
        )

        if regressions:
            reg_ids = ", ".join(r.case_id for r in regressions)
            summary = (
                f"❌ REGRESIÓN DETECTADA ({len(regressions)} caso(s): {reg_ids}): "
                f"Pass Rate {baseline.pass_rate_pct}% → {candidate.pass_rate_pct}% ({delta_pass:+.1f}%)."
            )
        elif not gate_passed:
            summary = (
                f"❌ QUALITY GATE BLOQUEADO: Pass Rate {candidate.pass_rate_pct}% "
                f"por debajo del umbral mínimo exigido ({min_pass_rate_pct}%)."
            )
        elif improvements:
            imp_ids = ", ".join(i.case_id for i in improvements)
            summary = (
                f"✅ APROBADO CON MEJORAS ({len(improvements)} caso(s): {imp_ids}): "
                f"Pass Rate {baseline.pass_rate_pct}% → {candidate.pass_rate_pct}% ({delta_pass:+.1f}%), 0 regresiones."
            )
        else:
            summary = (
                f"✅ SIN REGRESIONES (Pass Rate: {candidate.pass_rate_pct}% | "
                f"Δ {delta_pass:+.1f}%): La corrida candidata mantiene o supera la línea base."
            )

        return BenchmarkComparisonReport(
            baseline_suite_name=baseline.suite_name,
            candidate_suite_name=candidate.suite_name,
            delta_pass_rate_pct=delta_pass,
            delta_faithfulness=round(
                candidate.avg_faithfulness - baseline.avg_faithfulness, 2
            ),
            delta_tool_accuracy=round(
                candidate.avg_tool_accuracy - baseline.avg_tool_accuracy, 2
            ),
            delta_safety_score=round(
                candidate.avg_safety_score - baseline.avg_safety_score, 2
            ),
            delta_contract_conformance=round(
                candidate.avg_contract_conformance - baseline.avg_contract_conformance, 2
            ),
            delta_freshness_score=round(
                candidate.avg_freshness_score - baseline.avg_freshness_score, 2
            ),
            delta_latency_ms=round(
                candidate.avg_latency_ms - baseline.avg_latency_ms, 2
            ),
            delta_cost_usd=round(
                candidate.total_cost_usd - baseline.total_cost_usd, 6
            ),
            regressions=regressions,
            improvements=improvements,
            case_diffs=case_diffs,
            gate_passed=gate_passed,
            summary=summary,
        )

    @staticmethod
    def _diff_case(
        case_id: str,
        base_item: BenchmarkCaseResult | None,
        cand_item: BenchmarkCaseResult | None,
    ) -> BenchmarkCaseDiff:
        if base_item is None and cand_item is not None:
            return BenchmarkCaseDiff(
                case_id=case_id,
                category=cand_item.test_case.category,
                status=CaseDiffStatus.ADDED,
                candidate_passed=cand_item.case_passed,
                candidate_score=cand_item.eval_report.overall_score,
                candidate_verdict=cand_item.eval_report.verdict.value,
                candidate_failure_layer=cand_item.eval_report.failure_layer.value,
            )
        if cand_item is None and base_item is not None:
            return BenchmarkCaseDiff(
                case_id=case_id,
                category=base_item.test_case.category,
                status=CaseDiffStatus.REMOVED,
                baseline_passed=base_item.case_passed,
                baseline_score=base_item.eval_report.overall_score,
                baseline_verdict=base_item.eval_report.verdict.value,
                baseline_failure_layer=base_item.eval_report.failure_layer.value,
            )

        assert base_item is not None and cand_item is not None
        b_pass = base_item.case_passed
        c_pass = cand_item.case_passed
        if b_pass and not c_pass:
            status = CaseDiffStatus.REGRESSION
        elif not b_pass and c_pass:
            status = CaseDiffStatus.IMPROVEMENT
        elif c_pass:
            status = CaseDiffStatus.UNCHANGED_PASS
        else:
            status = CaseDiffStatus.UNCHANGED_FAIL

        b_score = base_item.eval_report.overall_score
        c_score = cand_item.eval_report.overall_score
        return BenchmarkCaseDiff(
            case_id=case_id,
            category=cand_item.test_case.category,
            status=status,
            baseline_passed=b_pass,
            candidate_passed=c_pass,
            baseline_score=b_score,
            candidate_score=c_score,
            delta_score=round(c_score - b_score, 2),
            baseline_verdict=base_item.eval_report.verdict.value,
            candidate_verdict=cand_item.eval_report.verdict.value,
            baseline_failure_layer=base_item.eval_report.failure_layer.value,
            candidate_failure_layer=cand_item.eval_report.failure_layer.value,
        )

    @staticmethod
    def render_markdown(report: BenchmarkComparisonReport) -> str:
        lines = [
            "## 🔀 Regression Diff: Baseline vs Candidate",
            f"- **Estado del Gate:** {'✅ PASS' if report.gate_passed else '❌ FAIL'}",
            f"- **Resumen:** {report.summary}",
            f"- **Δ Pass Rate:** `{report.delta_pass_rate_pct:+.1f}%`",
            f"- **Δ Faithfulness:** `{report.delta_faithfulness:+.2f}` | **Δ Tool Contract:** `{report.delta_contract_conformance:+.2f}` | **Δ Freshness:** `{report.delta_freshness_score:+.2f}`",
            f"- **Δ Latencia:** `{report.delta_latency_ms:+.2f} ms` | **Δ Costo:** `${report.delta_cost_usd:+.6f}`",
            "",
            "| Case ID | Estado | Baseline | Candidate | Δ Score | Layer |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
        for diff in report.case_diffs:
            b_txt = f"{diff.baseline_verdict} ({diff.baseline_score})" if diff.baseline_verdict else "—"
            c_txt = f"{diff.candidate_verdict} ({diff.candidate_score})" if diff.candidate_verdict else "—"
            d_txt = f"{diff.delta_score:+.2f}" if diff.delta_score is not None else "—"
            layer = diff.candidate_failure_layer or diff.baseline_failure_layer or "NONE"
            lines.append(
                f"| `{diff.case_id}` | `{diff.status.value}` | {b_txt} | {c_txt} | `{d_txt}` | `{layer}` |"
            )
        return "\n".join(lines)
