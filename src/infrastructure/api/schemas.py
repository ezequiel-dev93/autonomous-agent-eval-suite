from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from src.core.models import (
    AgentTrajectory,
    BenchmarkSuiteResult,
    GoldenTestCase,
    TraceReplayResult,
)


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "autonomous-agent-eval-suite"
    version: str = "4.0.0"
    architecture: str = "hexagonal"
    golden_dataset_cases: int


class EvaluateTraceRequest(BaseModel):
    """Payload de entrada para auditar una trayectoria ReAct en tiempo real."""

    trajectory: AgentTrajectory
    golden_case: Optional[GoldenTestCase] = None


class ReplayTraceRequest(BaseModel):
    """Payload de entrada para re-auditoría offline ($0) de trazas JSON / JSONL."""

    raw_payload: str = Field(min_length=2)
    include_otel_spans: bool = False


class ReplayTraceResponse(BaseModel):
    replay: TraceReplayResult
    otel_spans: Optional[Dict[str, Any]] = None


class RunBenchmarkRequest(BaseModel):
    """Parámetros de ejecución para el Quality Gate sobre el Golden Dataset."""

    min_pass_rate_pct: float = Field(default=100.0, ge=0.0, le=100.0)
    case_ids: Optional[List[str]] = None


class RunBenchmarkResponse(BaseModel):
    gate_passed: bool
    min_pass_rate_pct: float
    suite_result: BenchmarkSuiteResult
    markdown_report: str
