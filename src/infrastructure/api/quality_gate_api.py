import hmac
import os
from dataclasses import dataclass
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Response

from src.core.models import EvalReport
from src.core.ports import IAgentPlanner, IEvalJudge, IToolSandbox
from src.infrastructure.api.schemas import (
    EvaluateTraceRequest,
    HealthResponse,
    ReplayTraceRequest,
    ReplayTraceResponse,
    RunBenchmarkRequest,
    RunBenchmarkResponse,
)
from src.infrastructure.judges.deterministic_judge import DeterministicEvalJudge
from src.infrastructure.planners.deterministic_planner import DeterministicReActPlanner
from src.infrastructure.tools.enterprise_sandbox import EnterpriseToolSandbox
from src.use_cases.evaluate_trace import EvaluateTraceUseCase
from src.use_cases.replay_trace import ReplayTraceUseCase
from src.use_cases.run_agent_with_eval import RunAgentWithEvalUseCase
from src.use_cases.run_benchmark_suite import (
    DEFAULT_GOLDEN_DATASET,
    RunBenchmarkSuiteUseCase,
)


@dataclass(frozen=True)
class _ApiServices:
    evaluate_uc: EvaluateTraceUseCase
    replay_uc: ReplayTraceUseCase
    benchmark_uc: RunBenchmarkSuiteUseCase
    expected_api_key: str


def _build_api_key_verifier(expected_api_key: str):
    def verify_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
        if not expected_api_key:
            return
        if not x_api_key or not hmac.compare_digest(x_api_key, expected_api_key):
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing X-API-Key header.",
            )

    return verify_api_key


def _register_routes(app: FastAPI, services: _ApiServices) -> None:
    auth_dep = Depends(_build_api_key_verifier(services.expected_api_key))

    @app.get("/health", response_model=HealthResponse, tags=["Health"])
    def health() -> HealthResponse:
        return HealthResponse(golden_dataset_cases=len(DEFAULT_GOLDEN_DATASET))

    @app.post(
        "/v1/evaluate",
        response_model=EvalReport,
        dependencies=[auth_dep],
        tags=["Quality Gate"],
    )
    def evaluate_trace(
        payload: EvaluateTraceRequest, response: Response
    ) -> EvalReport:
        report = services.evaluate_uc.execute(
            trajectory=payload.trajectory,
            golden_case=payload.golden_case,
        )
        response.headers["X-Eval-Verdict"] = report.verdict.value
        response.headers["X-Failure-Layer"] = report.failure_layer.value
        response.headers["X-Trace-Id"] = report.trajectory.trace_id
        return report

    @app.post(
        "/v1/replay",
        response_model=ReplayTraceResponse,
        dependencies=[auth_dep],
        tags=["Trace Replay"],
    )
    def replay_trace(
        payload: ReplayTraceRequest, response: Response
    ) -> ReplayTraceResponse:
        try:
            replay_res = services.replay_uc.replay_from_json(payload.raw_payload)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid trace payload for offline replay: {exc}",
            ) from exc

        otel_spans = (
            ReplayTraceUseCase.export_opentelemetry_spans(replay_res.replayed_report)
            if payload.include_otel_spans
            else None
        )
        response.headers["X-Eval-Verdict"] = replay_res.replayed_report.verdict.value
        response.headers["X-Trace-Id"] = replay_res.trace_id
        return ReplayTraceResponse(replay=replay_res, otel_spans=otel_spans)

    @app.post(
        "/v1/benchmark",
        response_model=RunBenchmarkResponse,
        dependencies=[auth_dep],
        tags=["CI/CD Benchmark"],
    )
    def run_benchmark(
        payload: RunBenchmarkRequest, response: Response
    ) -> RunBenchmarkResponse:
        dataset = DEFAULT_GOLDEN_DATASET
        if payload.case_ids is not None:
            requested = set(payload.case_ids)
            dataset = [tc for tc in DEFAULT_GOLDEN_DATASET if tc.case_id in requested]
            if not dataset:
                raise HTTPException(
                    status_code=404,
                    detail="None of the requested case_ids exist in DEFAULT_GOLDEN_DATASET.",
                )

        suite_res = services.benchmark_uc.execute(dataset=dataset)
        gate_passed = suite_res.pass_rate_pct >= payload.min_pass_rate_pct
        response.headers["X-Gate-Passed"] = str(gate_passed).lower()
        return RunBenchmarkResponse(
            gate_passed=gate_passed,
            min_pass_rate_pct=payload.min_pass_rate_pct,
            suite_result=suite_res,
            markdown_report=RunBenchmarkSuiteUseCase.render_markdown(suite_res),
        )


def create_quality_gate_app(
    judge: Optional[IEvalJudge] = None,
    sandbox: Optional[IToolSandbox] = None,
    planner: Optional[IAgentPlanner] = None,
    api_key: Optional[str] = None,
) -> FastAPI:
    """
    Factory del Driving Adapter FastAPI (v4.0) con Inyección de Dependencias.
    Mantiene el núcleo Hexagonal 100% desacoplado del transporte HTTP.
    """
    resolved_judge = judge or DeterministicEvalJudge()
    resolved_sandbox = sandbox or EnterpriseToolSandbox()
    resolved_planner = planner or DeterministicReActPlanner()
    resolved_key = (
        api_key if api_key is not None else os.getenv("QUALITY_GATE_API_KEY", "")
    ).strip()

    runner = RunAgentWithEvalUseCase(
        sandbox=resolved_sandbox,
        planner=resolved_planner,
        judge=resolved_judge,
        max_steps=5,
    )
    services = _ApiServices(
        evaluate_uc=EvaluateTraceUseCase(judge=resolved_judge),
        replay_uc=ReplayTraceUseCase(judge=resolved_judge),
        benchmark_uc=RunBenchmarkSuiteUseCase(runner=runner),
        expected_api_key=resolved_key,
    )

    api = FastAPI(
        title="Autonomous Agent Harness & AI Eval Quality Gate API",
        version="4.0.0",
        description=(
            "API REST Hexagonal para auditar trayectorias de agentes (0% alucinaciones, "
            "Unit Mismatch, Frescura Transitiva/Fail-Closed, Conflictos y FinOps), "
            "re-auditar trazas offline ($0) con OpenTelemetry y certificar suites CI/CD."
        ),
    )
    _register_routes(api, services)
    return api


app = create_quality_gate_app()


def run_api_server() -> None:
    import uvicorn

    host = os.getenv("QUALITY_GATE_HOST", "127.0.0.1")
    port = int(os.getenv("QUALITY_GATE_PORT", "8000"))
    uvicorn.run(
        "src.infrastructure.api.quality_gate_api:app",
        host=host,
        port=port,
        reload=False,
    )
