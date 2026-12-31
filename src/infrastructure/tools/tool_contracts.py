from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ValidationError

from src.core.models import (
    EvidenceFreshnessMeta,
    EvidenceMode,
    FaultInjectionMode,
    StalenessOrigin,
    ToolContractCheck,
    ToolExecutionOptions,
    ToolExecutionResult,
    ToolSpec,
    UpstreamSourceMeta,
)


class UpstreamSourcePayload(BaseModel):
    source_name: str
    record_id: str
    as_of: Optional[str] = None


class BaseSandboxTool(ABC):
    """
    Patrón Template Method + Command para herramientas del Sandbox (SOLID: SRP + OCP).
    Valida automáticamente el contrato Pydantic de entrada y salida (v1.2), delegando
    únicamente la lógica de negocio específica a `_run`.
    """

    schema_version: str = "1.2"
    default_max_future_skew_seconds: int = 60
    input_schema: type[BaseModel]
    output_schema: type[BaseModel]

    @property
    @abstractmethod
    def spec(self) -> ToolSpec:
        """Especificación declarativa de la herramienta en el catálogo del Sandbox."""
        pass

    @abstractmethod
    def _run(
        self,
        parsed_input: Any,
        mode: EvidenceMode,
        now: datetime,
    ) -> Tuple[str, Dict[str, Any], Optional[EvidenceFreshnessMeta]]:
        """Ejecuta la herramienta y devuelve (observation, payload_raw, evidence_meta)."""
        pass

    def execute(
        self,
        arguments: Dict[str, Any],
        mode: EvidenceMode,
        now: datetime,
        options: Optional[ToolExecutionOptions] = None,
    ) -> ToolExecutionResult:
        opts = options or ToolExecutionOptions()
        tool_name = self.spec.name
        try:
            parsed_input = self.input_schema.model_validate(arguments or {})
        except ValidationError as exc:
            errors = [
                f"{tool_name}.{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
                for e in exc.errors()
            ]
            return ToolExecutionResult(
                observation=f"[OBSERVATION ERROR] Violación de contrato de entrada en '{tool_name}': {'; '.join(errors)}",
                payload={},
                contract=ToolContractCheck(
                    tool_name=tool_name,
                    schema_version=self.schema_version,
                    input_valid=False,
                    output_valid=False,
                    conformed=False,
                    transient_error=False,
                    errors=errors,
                ),
                evidence=None,
            )

        if opts.fault_mode == FaultInjectionMode.TRANSIENT_TIMEOUT and opts.attempt == 1:
            return ToolExecutionResult(
                observation=(
                    f"[OBSERVATION TIMEOUT] Tiempo de espera agotado en '{tool_name}' "
                    f"(intento {opts.attempt} — error transitorio recuperable)."
                ),
                payload={},
                contract=ToolContractCheck(
                    tool_name=tool_name,
                    schema_version=self.schema_version,
                    input_valid=True,
                    output_valid=False,
                    conformed=False,
                    transient_error=True,
                    errors=[
                        f"Timeout transitorio de backend en '{tool_name}' (intento {opts.attempt})"
                    ],
                ),
                evidence=None,
            )

        observation, payload_raw, evidence = self._run_with_conflict(
            parsed_input, mode, now, opts.simulate_source_conflict
        )
        if opts.fault_mode == FaultInjectionMode.SCHEMA_DRIFT:
            payload_raw = self._inject_schema_drift(payload_raw)
        elif opts.fault_mode == FaultInjectionMode.PARTIAL_PAYLOAD:
            observation = f"{observation} | [PARTIAL PAYLOAD: metadatos secundarios truncados]"

        try:
            validated = self.output_schema.model_validate(payload_raw)
            return ToolExecutionResult(
                observation=observation,
                payload=validated.model_dump(),
                contract=ToolContractCheck(
                    tool_name=tool_name,
                    schema_version=self.schema_version,
                    input_valid=True,
                    output_valid=True,
                    conformed=True,
                    transient_error=False,
                    errors=[],
                ),
                evidence=evidence,
            )
        except ValidationError as exc:
            errors = [
                f"{tool_name}.output.{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
                for e in exc.errors()
            ]
            return ToolExecutionResult(
                observation=f"[OBSERVATION ERROR] Violación de contrato de salida (Schema Drift) en '{tool_name}': {'; '.join(errors)}",
                payload=payload_raw,
                contract=ToolContractCheck(
                    tool_name=tool_name,
                    schema_version=self.schema_version,
                    input_valid=True,
                    output_valid=False,
                    conformed=False,
                    transient_error=False,
                    errors=errors,
                ),
                evidence=evidence,
            )

    def _run_with_conflict(
        self,
        parsed_input: Any,
        mode: EvidenceMode,
        now: datetime,
        simulate_source_conflict: bool,
    ) -> Tuple[str, Dict[str, Any], Optional[EvidenceFreshnessMeta]]:
        """Hook opcional (Template Method) para herramientas que soportan simulación de conflicto documental."""
        return self._run(parsed_input, mode, now)

    @staticmethod
    def _inject_schema_drift(payload_raw: Dict[str, Any]) -> Dict[str, Any]:
        """Simula drift real del esquema de salida: rompe tipos numéricos clave y elimina campos requeridos."""
        corrupted = dict(payload_raw)
        for numeric_key in (
            "price_cop",
            "fee_usd",
            "monthly_payment_cop",
            "max_discount_pct",
            "documents_searched",
        ):
            if numeric_key in corrupted:
                corrupted[numeric_key] = "N/A_SCHEMA_DRIFT"
                break
        else:
            if corrupted:
                first_key = next(iter(corrupted))
                corrupted[first_key] = None
        corrupted.pop("as_of", None)
        return corrupted

    @staticmethod
    def serialize_upstreams(
        upstreams: List[UpstreamSourceMeta],
    ) -> List[Dict[str, Optional[str]]]:
        return [
            {
                "source_name": u.source_name,
                "record_id": u.record_id,
                "as_of": u.as_of.isoformat() if u.as_of is not None else None,
            }
            for u in upstreams
        ]

    @staticmethod
    def compute_future_skew_seconds(
        record_as_of: datetime,
        upstream_sources: List[UpstreamSourceMeta],
        now: datetime,
    ) -> float:
        skews = [0.0, (record_as_of - now).total_seconds()]
        skews.extend(
            (u.as_of - now).total_seconds()
            for u in upstream_sources
            if u.as_of is not None
        )
        return round(max(skews), 2)

    @staticmethod
    def build_evidence_meta(
        source_name: str,
        record_id: str,
        record_as_of: datetime,
        ttl_hours: int,
        now: datetime,
        upstream_sources: List[UpstreamSourceMeta],
    ) -> EvidenceFreshnessMeta:
        max_skew_allowed = BaseSandboxTool.default_max_future_skew_seconds
        future_skew_seconds = BaseSandboxTool.compute_future_skew_seconds(
            record_as_of=record_as_of,
            upstream_sources=upstream_sources,
            now=now,
        )
        is_future_dated = future_skew_seconds > max_skew_allowed

        record_age_hours = round(
            max(0.0, (now - record_as_of).total_seconds() / 3600.0), 2
        )
        unknown_upstreams = [u for u in upstream_sources if u.as_of is None]
        dated_upstreams = [u for u in upstream_sources if u.as_of is not None]
        has_unknown_upstream = len(unknown_upstreams) > 0

        # Fail-Closed: si algún upstream carece de as_of o hay timestamp futuro fuera de tolerancia,
        # NO se asume frescura ni se omite silenciosamente en min().
        oldest_upstream_as_of = (
            min(u.as_of for u in dated_upstreams)  # type: ignore[type-var]
            if (dated_upstreams and not has_unknown_upstream)
            else None
        )
        if has_unknown_upstream or is_future_dated:
            effective_as_of = None
            effective_age_hours = None
        else:
            effective_as_of = (
                min(record_as_of, oldest_upstream_as_of)
                if oldest_upstream_as_of is not None
                else record_as_of
            )
            effective_age_hours = round(
                max(0.0, (now - effective_as_of).total_seconds() / 3600.0), 2
            )

        record_stale = record_age_hours > ttl_hours
        upstream_stale = (
            oldest_upstream_as_of is not None
            and ((now - oldest_upstream_as_of).total_seconds() / 3600.0) > ttl_hours
        )
        if is_future_dated:
            origin = StalenessOrigin.FUTURE_DATED
        elif record_stale:
            origin = StalenessOrigin.DIRECT_RECORD
        elif upstream_stale:
            origin = StalenessOrigin.STALE_UPSTREAM
        elif has_unknown_upstream:
            origin = StalenessOrigin.UNKNOWN_UPSTREAM_AGE
        else:
            origin = StalenessOrigin.NONE

        return EvidenceFreshnessMeta(
            source_name=source_name,
            record_id=record_id,
            as_of=record_as_of,
            ttl_hours=ttl_hours,
            age_hours=record_age_hours,
            is_stale=record_stale or upstream_stale or has_unknown_upstream or is_future_dated,
            upstream_sources=upstream_sources,
            oldest_upstream_as_of=oldest_upstream_as_of,
            effective_as_of=effective_as_of,
            effective_age_hours=effective_age_hours,
            has_unknown_upstream_age=has_unknown_upstream,
            future_skew_seconds=future_skew_seconds,
            max_future_skew_seconds=max_skew_allowed,
            staleness_origin=origin,
        )
