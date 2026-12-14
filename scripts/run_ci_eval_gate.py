import argparse
import os
import sys
from pathlib import Path
from typing import Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.core.models import BenchmarkSuiteResult
from src.infrastructure.judges.deterministic_judge import DeterministicEvalJudge
from src.infrastructure.planners.deterministic_planner import DeterministicReActPlanner
from src.infrastructure.tools.enterprise_sandbox import EnterpriseToolSandbox
from src.use_cases.compare_benchmarks import CompareBenchmarksUseCase
from src.use_cases.run_agent_with_eval import RunAgentWithEvalUseCase
from src.use_cases.run_benchmark_suite import (
    DEFAULT_GOLDEN_DATASET,
    RunBenchmarkSuiteUseCase,
)


def run_ci_gate(
    min_pass_rate: float = 100.0,
    baseline_path: Optional[str] = None,
    save_baseline_path: Optional[str] = None,
    report_md_path: Optional[str] = None,
) -> int:
    sandbox = EnterpriseToolSandbox()
    planner = DeterministicReActPlanner(simulate_hallucination=False)
    judge = DeterministicEvalJudge()
    runner = RunAgentWithEvalUseCase(sandbox=sandbox, planner=planner, judge=judge)
    bench_uc = RunBenchmarkSuiteUseCase(runner=runner)

    candidate = bench_uc.execute(DEFAULT_GOLDEN_DATASET)
    md_sections = [RunBenchmarkSuiteUseCase.render_markdown(candidate)]
    gate_passed = candidate.pass_rate_pct >= min_pass_rate

    if save_baseline_path:
        out_path = Path(save_baseline_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(candidate.model_dump_json(indent=2), encoding="utf-8")
        print(f"📌 Baseline guardado en: {out_path}")

    if baseline_path:
        base_file = Path(baseline_path)
        baseline = BenchmarkSuiteResult.model_validate_json(
            base_file.read_text(encoding="utf-8")
        )
        comparison = CompareBenchmarksUseCase().execute(
            baseline=baseline,
            candidate=candidate,
            min_pass_rate_pct=min_pass_rate,
        )
        gate_passed = gate_passed and comparison.gate_passed
        md_sections.append(CompareBenchmarksUseCase.render_markdown(comparison))
        print(comparison.summary)

    full_md = "\n\n---\n\n".join(md_sections) + "\n"
    if report_md_path:
        rep_path = Path(report_md_path)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(full_md, encoding="utf-8")
        print(f"📝 Reporte CI/CD Markdown generado en: {rep_path}")

    print(
        f"⚖️ CI/CD Eval Gate: {'PASS' if gate_passed else 'FAIL'} | "
        f"Pass Rate: {candidate.pass_rate_pct}% ({candidate.passed_cases}/{candidate.total_cases}) | "
        f"Min Required: {min_pass_rate}%"
    )
    return 0 if gate_passed else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ejecuta el Golden Dataset Quality Gate para pipelines CI/CD ($0 costo)."
    )
    parser.add_argument(
        "--min-pass-rate",
        type=float,
        default=100.0,
        help="Pass Rate mínimo exigido (0-100) para aprobar el gate (default: 100.0).",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="Ruta a un archivo baseline.json previo para calcular Regression Diff.",
    )
    parser.add_argument(
        "--save-baseline",
        type=str,
        default=None,
        help="Ruta donde exportar el snapshot JSON de la corrida actual.",
    )
    parser.add_argument(
        "--report-md",
        type=str,
        default=None,
        help="Ruta donde guardar el reporte Markdown de certificación CI/CD.",
    )
    args = parser.parse_args()
    exit_code = run_ci_gate(
        min_pass_rate=args.min_pass_rate,
        baseline_path=args.baseline,
        save_baseline_path=args.save_baseline,
        report_md_path=args.report_md,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
