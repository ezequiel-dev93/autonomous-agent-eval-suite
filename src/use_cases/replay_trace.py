import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.core.models import (
    AgentTrajectory,
    EvalReport,
    EvalVerdict,
    GoldenTestCase,
    ReActStep,
    TraceReplayResult,
)
from src.core.ports import IEvalJudge


class ReplayTraceUseCase:
    """
    Caso de uso puro (v3.2 — Trace Replay & Observabilidad OpenTelemetry / JSONL):
    1. Re-audita trazas guardadas (`AgentTrajectory` o `EvalReport` en JSON/JSONL) a $0 costo
       sin volver a invocar el LLM ni herramientas externas.
    2. Exporta reportes en formato `.jsonl` (BigQuery / Snowflake / replay) y spans compatibles
       con OpenTelemetry OTLP/JSON (`resourceSpans`).
    """

    def __init__(self, judge: IEvalJudge) -> None:
        self._judge = judge

    def replay_trajectory(
        self,
        trajectory: AgentTrajectory,
        golden_case: Optional[GoldenTestCase] = None,
        original_report: Optional[EvalReport] = None,
        source_format: str = "agent_trajectory_json",
    ) -> TraceReplayResult:
        replayed = self._judge.evaluate_trajectory(
            trajectory=trajectory, golden_case=golden_case
        )
        orig_verdict = original_report.verdict if original_report is not None else None
        orig_score = original_report.overall_score if original_report is not None else None
        changed = orig_verdict is not None and orig_verdict != replayed.verdict

        if changed and orig_verdict is not None:
            summary = (
                f"🔄 CAMBIO DE VEREDICTO EN REPLAY: {orig_verdict.value} → {replayed.verdict.value} "
                f"(Layer: {replayed.failure_layer.value} | Score: {orig_score} → {replayed.overall_score}). "
                "El Quality Gate actual detectó una condición distinta a la evaluación original."
            )
        elif orig_verdict is not None:
            summary = (
                f"✅ REPLAY CONSISTENTE: Veredicto confirmado en {replayed.verdict.value} "
                f"(Layer: {replayed.failure_layer.value} | Score: {replayed.overall_score:.2f})."
            )
        else:
            summary = (
                f"🔬 RE-AUDITORÍA OFFLINE COMPLETADA ($0): Veredicto {replayed.verdict.value} "
                f"(Layer: {replayed.failure_layer.value} | Score: {replayed.overall_score:.2f})."
            )

        return TraceReplayResult(
            trace_id=trajectory.trace_id,
            source_format=source_format,
            replayed_report=replayed,
            original_verdict=orig_verdict,
            original_score=orig_score,
            verdict_changed=changed,
            summary=summary,
        )

    def replay_from_json(
        self,
        raw_text: str,
        golden_case: Optional[GoldenTestCase] = None,
    ) -> TraceReplayResult:
        parsed_obj, is_jsonl = self._parse_json_or_jsonl(raw_text)
        if "trajectory" in parsed_obj:
            orig_report = EvalReport.model_validate(parsed_obj)
            fmt = "jsonl_eval_report" if is_jsonl else "eval_report_json"
            return self.replay_trajectory(
                trajectory=orig_report.trajectory,
                golden_case=golden_case,
                original_report=orig_report,
                source_format=fmt,
            )

        trajectory = AgentTrajectory.model_validate(parsed_obj)
        fmt = "jsonl_trajectory" if is_jsonl else "agent_trajectory_json"
        return self.replay_trajectory(
            trajectory=trajectory,
            golden_case=golden_case,
            original_report=None,
            source_format=fmt,
        )

    @staticmethod
    def export_jsonl(reports: Sequence[EvalReport]) -> str:
        return "\n".join(r.model_dump_json() for r in reports) + ("\n" if reports else "")

    @classmethod
    def export_opentelemetry_spans(
        cls,
        report: EvalReport,
        service_name: str = "agent-harness-eval-suite",
    ) -> Dict[str, Any]:
        traj = report.trajectory
        trace_id = traj.trace_id[:32].ljust(32, "0")
        root_span_id = cls._deterministic_span_id(f"{trace_id}:root")
        start_ns = int(traj.timestamp.timestamp() * 1_000_000_000)
        end_ns = start_ns + int(max(1.0, traj.total_latency_ms) * 1_000_000)

        root_attrs = [
            cls._otel_attr("agent.verdict", report.verdict.value),
            cls._otel_attr("agent.failure_layer", report.failure_layer.value),
            cls._otel_attr("agent.overall_score", report.overall_score),
            cls._otel_attr("agent.harness.contract_conformed", report.harness_contract_conformed),
            cls._otel_attr("agent.eval.hallucination_detected", report.hallucination_detected),
            cls._otel_attr("agent.eval.unit_mismatch_detected", report.unit_mismatch_detected),
            cls._otel_attr("agent.eval.stale_evidence_detected", report.stale_evidence_detected),
            cls._otel_attr("agent.eval.staleness_origin", report.staleness_origin.value),
            cls._otel_attr("agent.eval.evidence_conflict_detected", report.evidence_conflict_detected),
            cls._otel_attr("agent.eval.budget_exceeded", report.budget_exceeded),
            cls._otel_attr("agent.harness.total_retries", traj.total_retries),
            cls._otel_attr("agent.harness.duplicate_calls", traj.duplicate_tool_calls),
            cls._otel_attr("gen_ai.usage.estimated_tokens", traj.estimated_tokens),
            cls._otel_attr("gen_ai.usage.estimated_cost_usd", traj.estimated_cost_usd),
        ]

        spans: List[Dict[str, Any]] = [
            {
                "traceId": trace_id,
                "spanId": root_span_id,
                "name": "agent.harness.run",
                "kind": 1,
                "startTimeUnixNano": str(start_ns),
                "endTimeUnixNano": str(end_ns),
                "attributes": root_attrs,
                "status": {
                    "code": 1 if report.verdict == EvalVerdict.PASS else 2,
                    "message": report.judge_summary,
                },
            }
        ]

        cursor_ns = start_ns
        for step in traj.steps:
            step_span, cursor_ns = cls._build_step_span(
                trace_id=trace_id,
                parent_span_id=root_span_id,
                step=step,
                start_ns=cursor_ns,
            )
            spans.append(step_span)

        return {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            cls._otel_attr("service.name", service_name),
                            cls._otel_attr("service.version", "3.2.0"),
                        ]
                    },
                    "scopeSpans": [
                        {
                            "scope": {"name": "autonomous-agent-eval-suite", "version": "3.2.0"},
                            "spans": spans,
                        }
                    ],
                }
            ]
        }

    @classmethod
    def _build_step_span(
        cls,
        trace_id: str,
        parent_span_id: str,
        step: ReActStep,
        start_ns: int,
    ) -> Tuple[Dict[str, Any], int]:
        step_end_ns = start_ns + int(max(0.1, step.latency_ms) * 1_000_000)
        attrs = [
            cls._otel_attr("agent.step.number", step.step_number),
            cls._otel_attr("agent.step.tool", step.action_tool or "synthesize_final_answer"),
            cls._otel_attr("agent.step.retries_used", step.retries_used),
            cls._otel_attr("agent.step.was_duplicate", step.was_duplicate_call),
            cls._otel_attr("agent.step.cache_hit", step.served_from_idempotency_cache),
        ]
        if step.tool_contract is not None:
            attrs.append(
                cls._otel_attr("tool.contract.conformed", step.tool_contract.conformed)
            )
            attrs.append(
                cls._otel_attr("tool.contract.schema_version", step.tool_contract.schema_version)
            )
        if step.evidence_meta is not None:
            attrs.append(
                cls._otel_attr("evidence.record_id", step.evidence_meta.record_id)
            )
            attrs.append(cls._otel_attr("evidence.is_stale", step.evidence_meta.is_stale))
            attrs.append(
                cls._otel_attr(
                    "evidence.staleness_origin",
                    step.evidence_meta.staleness_origin.value,
                )
            )

        status_ok = step.tool_contract is None or step.tool_contract.conformed
        span = {
            "traceId": trace_id,
            "spanId": cls._deterministic_span_id(f"{trace_id}:step:{step.step_number}"),
            "parentSpanId": parent_span_id,
            "name": f"agent.react.step.{step.step_number}",
            "kind": 1,
            "startTimeUnixNano": str(start_ns),
            "endTimeUnixNano": str(step_end_ns),
            "attributes": attrs,
            "status": {"code": 1 if status_ok else 2},
        }
        return span, step_end_ns

    @staticmethod
    def _parse_json_or_jsonl(raw_text: str) -> Tuple[Dict[str, Any], bool]:
        stripped = raw_text.strip()
        if not stripped:
            raise ValueError("El archivo de traza está vacío.")
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                return obj, False
        except json.JSONDecodeError:
            pass

        for line in stripped.splitlines():
            clean_line = line.strip()
            if not clean_line:
                continue
            obj = json.loads(clean_line)
            if isinstance(obj, dict):
                return obj, True
        raise ValueError("No se encontró un objeto JSON válido de AgentTrajectory o EvalReport.")

    @staticmethod
    def _deterministic_span_id(seed: str) -> str:
        return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _otel_attr(key: str, value: Any) -> Dict[str, Any]:
        if isinstance(value, bool):
            return {"key": key, "value": {"boolValue": value}}
        if isinstance(value, int):
            return {"key": key, "value": {"intValue": str(value)}}
        if isinstance(value, float):
            return {"key": key, "value": {"doubleValue": value}}
        return {"key": key, "value": {"stringValue": str(value)}}
