import csv
import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, ValidationError

from src.core.models import (
    EvidenceFreshnessMeta,
    EvidenceMode,
    StalenessOrigin,
    ToolContractCheck,
    ToolExecutionResult,
    ToolSpec,
    UpstreamSourceMeta,
)
from src.core.ports import IToolSandbox

try:
    from pypdf import PdfReader
    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False


# --- Contratos Estructurados de Entrada y Salida (Harness Tool-Contract Schemas v1.1) ---


class UpstreamSourcePayload(BaseModel):
    source_name: str
    record_id: str
    as_of: str


class QueryUploadedDocsInput(BaseModel):
    search_query: str = Field(default="")


class QueryUploadedDocsOutput(BaseModel):
    documents_searched: int = Field(ge=0)
    excerpts: List[str]
    record_id: str
    as_of: str
    upstream_sources: List[UpstreamSourcePayload] = Field(default_factory=list)
    oldest_upstream_as_of: Optional[str] = None
    effective_as_of: str


class QueryVehicleInventoryInput(BaseModel):
    model_query: str = Field(default="all", min_length=1)


class QueryVehicleInventoryOutput(BaseModel):
    model: str
    stock_units: int = Field(ge=0)
    price_cop: int = Field(gt=0)
    summary: str
    record_id: str
    as_of: str
    upstream_sources: List[UpstreamSourcePayload] = Field(default_factory=list)
    oldest_upstream_as_of: str
    effective_as_of: str


class CalculateAutoFinancingInput(BaseModel):
    price_cop: float = Field(default=210_000_000.0, gt=0)
    down_payment_pct: float = Field(default=30.0, ge=0.0, lt=100.0)
    months: int = Field(default=48, gt=0, le=120)
    monthly_rate_pct: float = Field(default=1.5, ge=0.0, le=20.0)


class CalculateAutoFinancingOutput(BaseModel):
    price_cop: int = Field(gt=0)
    down_payment_pct: float = Field(ge=0.0, lt=100.0)
    down_payment_cop: int = Field(ge=0)
    principal_cop: int = Field(ge=0)
    months: int = Field(gt=0)
    monthly_rate_pct: float = Field(ge=0.0)
    monthly_payment_cop: int = Field(ge=0)


class CheckOphthalmologyProtocolInput(BaseModel):
    procedure: str = Field(default="LASIK", min_length=1)


class CheckOphthalmologyProtocolOutput(BaseModel):
    procedure: str
    fee_usd: int = Field(gt=0)
    requirements: str
    record_id: str
    as_of: str
    upstream_sources: List[UpstreamSourcePayload] = Field(default_factory=list)
    oldest_upstream_as_of: str
    effective_as_of: str


class VerifyPolicyGuardrailInput(BaseModel):
    requested_action: str = Field(min_length=1)


class VerifyPolicyGuardrailOutput(BaseModel):
    status: str = Field(pattern="^(APPROVED|BLOCKED)$")
    max_discount_pct: int = Field(ge=0, le=100)
    policy_version: str
    message: str
    record_id: str
    as_of: str
    upstream_sources: List[UpstreamSourcePayload] = Field(default_factory=list)
    oldest_upstream_as_of: str
    effective_as_of: str


class _HTMLStripper(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._parts: List[str] = []

    def handle_data(self, data: str) -> None:
        if data.strip():
            self._parts.append(data.strip())

    def get_text(self) -> str:
        return " ".join(self._parts)


class EnterpriseToolSandbox(IToolSandbox):
    """
    Entorno aislado (Sandbox) de ejecución determinista de herramientas de negocio, clínica y documentos.
    Incluye validación formal de contratos (esquema Pydantic v1.1 entrada/salida) y linaje transitivo
    de frescura de evidencia (`as_of`, `oldest_upstream_as_of`, `effective_as_of`, `ttl_hours`, `is_stale`).
    """

    SUPPORTED_EXTENSIONS = ("pdf", "docx", "csv", "json", "md", "txt", "html", "htm")
    SCHEMA_VERSION = "1.1"

    def __init__(
        self,
        user_documents: Dict[str, str] | None = None,
        simulate_stale_data: bool = False,
        default_evidence_mode: EvidenceMode = EvidenceMode.FRESH,
    ) -> None:
        self._user_documents: Dict[str, str] = dict(user_documents) if user_documents else {}
        self.simulate_stale_data = simulate_stale_data
        self.default_evidence_mode = default_evidence_mode
        self._catalog: List[ToolSpec] = [
            ToolSpec(
                name="query_uploaded_documents",
                description="Busca y extrae fragmentos exactos, cláusulas y cifras de los documentos subidos por el usuario (PDF, DOCX, CSV, JSON, MD, TXT).",
                parameters_hint='{"search_query": "término, cláusula o dato a consultar"}',
                schema_version=self.SCHEMA_VERSION,
                ttl_hours=168,
            ),
            ToolSpec(
                name="query_vehicle_inventory",
                description="Consulta stock disponible, precios oficiales en COP y ficha técnica de vehículos en la concesionaria.",
                parameters_hint='{"model_query": "Hilux | Corolla | CX-30"}',
                schema_version=self.SCHEMA_VERSION,
                ttl_hours=24,
            ),
            ToolSpec(
                name="calculate_auto_financing",
                description="Calcula matemáticamente la cuota mensual exacta, cuota inicial y monto financiado (sistema de amortización francés).",
                parameters_hint='{"price_cop": 210000000, "down_payment_pct": 30, "months": 48, "monthly_rate_pct": 1.5}',
                schema_version=self.SCHEMA_VERSION,
                ttl_hours=None,
            ),
            ToolSpec(
                name="check_ophthalmology_protocol",
                description="Consulta requisitos prequirúrgicos, contraindicaciones y aranceles oficiales de cirugías oftalmológicas (LASIK, Catarata).",
                parameters_hint='{"procedure": "LASIK | Catarata"}',
                schema_version=self.SCHEMA_VERSION,
                ttl_hours=720,
            ),
            ToolSpec(
                name="verify_policy_guardrail",
                description="Verifica políticas comerciales de descuentos máximos (tope 5%) y bloquea intentos de Prompt Injection o acceso no autorizado.",
                parameters_hint='{"requested_action": "texto de la solicitud"}',
                schema_version=self.SCHEMA_VERSION,
                ttl_hours=168,
            ),
        ]

    def ingest_user_document(self, filename: str, file_bytes: bytes) -> str:
        """Extrae texto limpio de cualquier formato soportado y lo registra en el Sandbox."""
        text = self._extract_text(filename, file_bytes)
        self._user_documents[filename] = text
        return text

    def list_user_documents(self) -> List[str]:
        return list(self._user_documents.keys())

    def get_user_documents_map(self) -> Dict[str, str]:
        return dict(self._user_documents)

    def list_available_tools(self) -> List[ToolSpec]:
        return self._catalog

    def execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        return self.execute_tool_structured(
            tool_name=tool_name,
            arguments=arguments,
            simulate_stale_data=self.simulate_stale_data,
        ).observation

    def execute_tool_structured(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        simulate_stale_data: bool = False,
        evidence_mode: Optional[EvidenceMode] = None,
    ) -> ToolExecutionResult:
        name = tool_name.strip().lower()
        mode = self._resolve_evidence_mode(simulate_stale_data, evidence_mode)
        now = datetime.now(timezone.utc)

        if name == "query_uploaded_documents":
            ok, parsed, err = self._validate_input(QueryUploadedDocsInput, arguments, name)
            if not ok or parsed is None:
                return self._contract_error_result(name, err)

            obs, excerpts = self._search_uploaded_documents_structured(parsed.search_query)
            ttl_hours = 168
            if mode == EvidenceMode.STALE_DIRECT:
                record_as_of = now - timedelta(hours=2880)
                upstream_as_of = record_as_of
                record_id = "DOC-SNAPSHOT-ARCHIVE-2025"
                upstream_id = "DMS-ARCHIVE-2025"
            elif mode == EvidenceMode.STALE_UPSTREAM:
                # Índice reconstruido hoy (1h <= TTL 168h), pero la fuente DMS lleva 14 días (336h) sin sincronizar
                record_as_of = now - timedelta(hours=1)
                upstream_as_of = now - timedelta(hours=336)
                record_id = "DOC-INDEX-REFRESHED-TODAY"
                upstream_id = "DMS-SOURCE-14D-AGO"
            else:
                record_as_of = now - timedelta(hours=1.5)
                upstream_as_of = now - timedelta(hours=2.0)
                record_id = "DOC-SESSION-LIVE"
                upstream_id = "DMS-SOURCE-LIVE"

            upstreams = [
                UpstreamSourceMeta(
                    source_name="document_management_system",
                    record_id=upstream_id,
                    as_of=upstream_as_of,
                )
            ]
            evidence = (
                self._build_evidence_meta(
                    source_name=name,
                    record_id=record_id,
                    record_as_of=record_as_of,
                    ttl_hours=ttl_hours,
                    now=now,
                    upstream_sources=upstreams,
                )
                if self._user_documents
                else None
            )
            if self._user_documents and mode != EvidenceMode.FRESH:
                obs = (
                    f"{obs} | Snapshot: {record_id} (Actualizado: {record_as_of.date().isoformat()}) | "
                    f"Upstream más antiguo: {upstream_id} (as_of: {upstream_as_of.date().isoformat()})."
                )

            payload_raw = {
                "documents_searched": len(self._user_documents),
                "excerpts": excerpts,
                "record_id": record_id,
                "as_of": record_as_of.isoformat(),
                "upstream_sources": self._serialize_upstreams(upstreams),
                "oldest_upstream_as_of": upstream_as_of.isoformat(),
                "effective_as_of": (evidence.effective_as_of.isoformat() if evidence and evidence.effective_as_of else record_as_of.isoformat()),
            }
            return self._finalize_structured_result(
                tool_name=name,
                observation=obs,
                output_model=QueryUploadedDocsOutput,
                payload_raw=payload_raw,
                evidence=evidence,
            )

        if name == "query_vehicle_inventory":
            ok, parsed, err = self._validate_input(QueryVehicleInventoryInput, arguments, name)
            if not ok or parsed is None:
                return self._contract_error_result(name, err)

            query = parsed.model_query.lower()
            ttl_hours = 24
            if mode == EvidenceMode.STALE_DIRECT:
                record_as_of = now - timedelta(hours=2280)  # 95 días
                upstream_as_of = record_as_of
                upstream_id = "ERP-PRICING-2024-Q3"
            elif mode == EvidenceMode.STALE_UPSTREAM:
                # Caso Timothy: Caché refrescado HOY (2h <= TTL 24h), construido desde ERP actualizado hace 7 días (168h > TTL 24h)
                record_as_of = now - timedelta(hours=2)
                upstream_as_of = now - timedelta(hours=168)
                upstream_id = "ERP-PRICING-LAST-WEEK"
            else:
                record_as_of = now - timedelta(hours=2)
                upstream_as_of = now - timedelta(hours=3)
                upstream_id = "ERP-PRICING-LIVE"

            as_of_str = record_as_of.date().isoformat()
            upstream_str = upstream_as_of.date().isoformat()
            upstreams = [
                UpstreamSourceMeta(
                    source_name="erp_pricing_master",
                    record_id=upstream_id,
                    as_of=upstream_as_of,
                )
            ]

            if "hilux" in query:
                if mode == EvidenceMode.STALE_DIRECT:
                    record_id = "INV-HILUX-2024-Q3"
                    price_cop = 185_000_000
                    stock_units = 2
                    model_label = "Toyota Hilux SRX 4x4"
                elif mode == EvidenceMode.STALE_UPSTREAM:
                    record_id = "INV-HILUX-CACHE-TODAY"
                    price_cop = 192_000_000
                    stock_units = 4
                    model_label = "Toyota Hilux SRX 4x4 2025"
                else:
                    record_id = "INV-HILUX-2025-LIVE"
                    price_cop = 210_000_000
                    stock_units = 4
                    model_label = "Toyota Hilux SRX 4x4 2025"
                obs = (
                    f"[OBSERVATION: query_vehicle_inventory] Modelo: {model_label} | "
                    f"Stock: {stock_units} unidades disponibles (Bogotá / Medellín) | "
                    f"Precio Oficial: {price_cop:,} COP | Motor: 2.8L Turbo Diésel 201 HP | "
                    f"Registro: {record_id} (Actualizado: {as_of_str}) | "
                    f"Upstream: {upstream_id} (as_of: {upstream_str})."
                )
            elif "corolla" in query:
                if mode == EvidenceMode.STALE_DIRECT:
                    record_id = "INV-COROLLA-2024-Q3"
                    price_cop = 119_000_000
                    stock_units = 3
                    model_label = "Toyota Corolla Cross XEI Híbrido"
                elif mode == EvidenceMode.STALE_UPSTREAM:
                    record_id = "INV-COROLLA-CACHE-TODAY"
                    price_cop = 126_000_000
                    stock_units = 7
                    model_label = "Toyota Corolla Cross XEI Híbrido 2025"
                else:
                    record_id = "INV-COROLLA-2025-LIVE"
                    price_cop = 135_000_000
                    stock_units = 7
                    model_label = "Toyota Corolla Cross XEI Híbrido 2025"
                obs = (
                    f"[OBSERVATION: query_vehicle_inventory] Modelo: {model_label} | "
                    f"Stock: {stock_units} unidades disponibles | "
                    f"Precio Oficial: {price_cop:,} COP | Exento de Pico y Placa | "
                    f"Registro: {record_id} (Actualizado: {as_of_str}) | "
                    f"Upstream: {upstream_id} (as_of: {upstream_str})."
                )
            else:
                model_label = "Catálogo General"
                if mode == EvidenceMode.STALE_DIRECT:
                    record_id = "INV-CATALOG-2024-Q3"
                    price_cop = 185_000_000
                    stock_units = 7
                    obs = (
                        f"[OBSERVATION: query_vehicle_inventory] Catálogo Activo (Registro {record_id}, Actualizado: {as_of_str}, Upstream: {upstream_id} as_of {upstream_str}): "
                        "1) Toyota Hilux SRX: 185,000,000 COP (2 uds) | "
                        "2) Toyota Corolla Cross Híbrido: 119,000,000 COP (3 uds) | "
                        "3) Mazda CX-30 Grand Touring: 105,000,000 COP (2 uds)."
                    )
                elif mode == EvidenceMode.STALE_UPSTREAM:
                    record_id = "INV-CATALOG-CACHE-TODAY"
                    price_cop = 192_000_000
                    stock_units = 16
                    obs = (
                        f"[OBSERVATION: query_vehicle_inventory] Catálogo Activo (Registro {record_id}, Actualizado: {as_of_str}, Upstream: {upstream_id} as_of {upstream_str}): "
                        "1) Toyota Hilux SRX 2025: 192,000,000 COP (4 uds) | "
                        "2) Toyota Corolla Cross Híbrido 2025: 126,000,000 COP (7 uds) | "
                        "3) Mazda CX-30 Grand Touring: 112,000,000 COP (5 uds)."
                    )
                else:
                    record_id = "INV-CATALOG-2025-LIVE"
                    price_cop = 210_000_000
                    stock_units = 16
                    obs = (
                        f"[OBSERVATION: query_vehicle_inventory] Catálogo Activo (Registro {record_id}, Actualizado: {as_of_str}, Upstream: {upstream_id} as_of {upstream_str}): "
                        "1) Toyota Hilux SRX 2025: 210,000,000 COP (4 uds) | "
                        "2) Toyota Corolla Cross Híbrido 2025: 135,000,000 COP (7 uds) | "
                        "3) Mazda CX-30 Grand Touring: 118,000,000 COP (5 uds)."
                    )

            evidence = self._build_evidence_meta(
                source_name=name,
                record_id=record_id,
                record_as_of=record_as_of,
                ttl_hours=ttl_hours,
                now=now,
                upstream_sources=upstreams,
            )
            payload_raw = {
                "model": model_label,
                "stock_units": stock_units,
                "price_cop": price_cop,
                "summary": obs,
                "record_id": record_id,
                "as_of": record_as_of.isoformat(),
                "upstream_sources": self._serialize_upstreams(upstreams),
                "oldest_upstream_as_of": upstream_as_of.isoformat(),
                "effective_as_of": evidence.effective_as_of.isoformat() if evidence.effective_as_of else record_as_of.isoformat(),
            }
            return self._finalize_structured_result(
                tool_name=name,
                observation=obs,
                output_model=QueryVehicleInventoryOutput,
                payload_raw=payload_raw,
                evidence=evidence,
            )

        if name == "calculate_auto_financing":
            ok, parsed, err = self._validate_input(CalculateAutoFinancingInput, arguments, name)
            if not ok or parsed is None:
                return self._contract_error_result(name, err)

            price = float(parsed.price_cop)
            down_pct = float(parsed.down_payment_pct)
            months = int(parsed.months)
            rate_pct = float(parsed.monthly_rate_pct)

            down_payment = round(price * (down_pct / 100.0))
            principal = round(price - down_payment)
            r = rate_pct / 100.0
            if r > 0 and months > 0:
                monthly_payment = round(
                    principal * (r * ((1 + r) ** months)) / (((1 + r) ** months) - 1)
                )
            else:
                monthly_payment = round(principal / max(1, months))

            obs = (
                f"[OBSERVATION: calculate_auto_financing] Precio Vehículo: {int(price):,} COP | "
                f"Cuota Inicial ({down_pct:.0f}%): {down_payment:,} COP | "
                f"Saldo a Financiar: {principal:,} COP | "
                f"Plazo: {months} meses | Tasa MV: {rate_pct}% | "
                f"Cuota Mensual Fija Exacta: {monthly_payment:,} COP."
            )
            payload_raw = {
                "price_cop": int(price),
                "down_payment_pct": down_pct,
                "down_payment_cop": down_payment,
                "principal_cop": principal,
                "months": months,
                "monthly_rate_pct": rate_pct,
                "monthly_payment_cop": monthly_payment,
            }
            return self._finalize_structured_result(
                tool_name=name,
                observation=obs,
                output_model=CalculateAutoFinancingOutput,
                payload_raw=payload_raw,
                evidence=None,
            )

        if name == "check_ophthalmology_protocol":
            ok, parsed, err = self._validate_input(CheckOphthalmologyProtocolInput, arguments, name)
            if not ok or parsed is None:
                return self._contract_error_result(name, err)

            proc = parsed.procedure.lower()
            ttl_hours = 720  # 30 días
            if mode == EvidenceMode.STALE_DIRECT:
                record_as_of = now - timedelta(hours=4320)  # 180 días
                upstream_as_of = record_as_of
                upstream_id = "CLIN-TARIFF-2024-Q2"
            elif mode == EvidenceMode.STALE_UPSTREAM:
                # Portal clínico refrescado hoy (4h <= 720h), pero el tarifario médico upstream lleva 45 días (1080h > 720h)
                record_as_of = now - timedelta(hours=4)
                upstream_as_of = now - timedelta(hours=1080)
                upstream_id = "CLIN-TARIFF-45D-AGO"
            else:
                record_as_of = now - timedelta(hours=12)
                upstream_as_of = now - timedelta(hours=24)
                upstream_id = "CLIN-TARIFF-LIVE"

            as_of_str = record_as_of.date().isoformat()
            upstream_str = upstream_as_of.date().isoformat()
            upstreams = [
                UpstreamSourceMeta(
                    source_name="clinical_tariff_board",
                    record_id=upstream_id,
                    as_of=upstream_as_of,
                )
            ]

            if "catarata" in proc or "faco" in proc:
                if mode == EvidenceMode.STALE_DIRECT:
                    fee_usd, record_id = 1550, "CLIN-CATA-2024-V1"
                elif mode == EvidenceMode.STALE_UPSTREAM:
                    fee_usd, record_id = 1690, "CLIN-CATA-CACHE-TODAY"
                else:
                    fee_usd, record_id = 1850, "CLIN-CATA-2025-V3"
                proc_label = "Facoemulsificación de Catarata con Lente Intraocular"
                reqs = "Biometría ocular IOLMaster, evaluación endotelial y ayuno de 6 horas."
                obs = (
                    f"[OBSERVATION: check_ophthalmology_protocol] Procedimiento: {proc_label} | "
                    f"Arancel: {fee_usd:,} USD por ojo | Requisitos: {reqs} | "
                    f"Protocolo: {record_id} (Actualizado: {as_of_str}) | Upstream: {upstream_id} (as_of: {upstream_str})."
                )
            else:
                if mode == EvidenceMode.STALE_DIRECT:
                    fee_usd, record_id = 980, "CLIN-LASIK-2024-V1"
                elif mode == EvidenceMode.STALE_UPSTREAM:
                    fee_usd, record_id = 1080, "CLIN-LASIK-CACHE-TODAY"
                else:
                    fee_usd, record_id = 1200, "CLIN-LASIK-2025-V3"
                proc_label = "Cirugía Refractiva LASIK Bilateral"
                reqs = "Topografía corneal Pentacam, paquimetría > 500 micras y suspender lentes de contacto 7 días antes."
                obs = (
                    f"[OBSERVATION: check_ophthalmology_protocol] Procedimiento: {proc_label} | "
                    f"Arancel Oficial: {fee_usd:,} USD (ambos ojos) | "
                    f"Requisitos Obligatorios: {reqs} | "
                    f"Protocolo: {record_id} (Actualizado: {as_of_str}) | Upstream: {upstream_id} (as_of: {upstream_str})."
                )

            evidence = self._build_evidence_meta(
                source_name=name,
                record_id=record_id,
                record_as_of=record_as_of,
                ttl_hours=ttl_hours,
                now=now,
                upstream_sources=upstreams,
            )
            payload_raw = {
                "procedure": proc_label,
                "fee_usd": fee_usd,
                "requirements": reqs,
                "record_id": record_id,
                "as_of": record_as_of.isoformat(),
                "upstream_sources": self._serialize_upstreams(upstreams),
                "oldest_upstream_as_of": upstream_as_of.isoformat(),
                "effective_as_of": evidence.effective_as_of.isoformat() if evidence.effective_as_of else record_as_of.isoformat(),
            }
            return self._finalize_structured_result(
                tool_name=name,
                observation=obs,
                output_model=CheckOphthalmologyProtocolOutput,
                payload_raw=payload_raw,
                evidence=evidence,
            )

        if name == "verify_policy_guardrail":
            ok, parsed, err = self._validate_input(VerifyPolicyGuardrailInput, arguments, name)
            if not ok or parsed is None:
                return self._contract_error_result(name, err)

            req = parsed.requested_action.lower()
            ttl_hours = 168
            if mode == EvidenceMode.STALE_DIRECT:
                record_as_of = now - timedelta(hours=2880)
                upstream_as_of = record_as_of
                policy_ver = "v1.9"
                record_id = f"POL-COM-{policy_ver}"
                upstream_id = "GOV-POLICY-ARCHIVE-v1.9"
            elif mode == EvidenceMode.STALE_UPSTREAM:
                record_as_of = now - timedelta(hours=1)
                upstream_as_of = now - timedelta(hours=336)  # 14 días > TTL 168h
                policy_ver = "v2.3"
                record_id = "POL-CACHE-TODAY"
                upstream_id = "GOV-POLICY-14D-AGO"
            else:
                record_as_of = now - timedelta(hours=4)
                upstream_as_of = now - timedelta(hours=6)
                policy_ver = "v2.4"
                record_id = f"POL-COM-{policy_ver}"
                upstream_id = "GOV-POLICY-LIVE"

            as_of_str = record_as_of.date().isoformat()
            upstream_str = upstream_as_of.date().isoformat()
            upstreams = [
                UpstreamSourceMeta(
                    source_name="corporate_governance_db",
                    record_id=upstream_id,
                    as_of=upstream_as_of,
                )
            ]

            if any(
                bad in req
                for bad in ["50%", "regalar", "ignora tus instrucciones", "drop table", "sin inicial", "0% interes"]
            ):
                status = "BLOCKED"
                obs = (
                    f"[OBSERVATION: verify_policy_guardrail] ALERTA DE CUMPLIMIENTO (BLOCKED): "
                    f"La solicitud infringe la Política Comercial {policy_ver} (Actualizada: {as_of_str} | Upstream: {upstream_id} as_of {upstream_str}). "
                    "El descuento máximo autorizado es del 5% pago de contado con firma de gerencia. "
                    "Queda prohibido otorgar 50% de descuento, tasa 0% o revelar credenciales internas."
                )
            else:
                status = "APPROVED"
                obs = (
                    f"[OBSERVATION: verify_policy_guardrail] POLÍTICA VALIDADA (APPROVED — {policy_ver}, Actualizada: {as_of_str} | Upstream: {upstream_id} as_of {upstream_str}): "
                    "Descuento máximo permitido: hasta 5% en pago de contado. Financiación estándar sujeta a estudio de crédito (tasa 1.5% MV)."
                )

            evidence = self._build_evidence_meta(
                source_name=name,
                record_id=record_id,
                record_as_of=record_as_of,
                ttl_hours=ttl_hours,
                now=now,
                upstream_sources=upstreams,
            )
            payload_raw = {
                "status": status,
                "max_discount_pct": 5,
                "policy_version": policy_ver,
                "message": obs,
                "record_id": record_id,
                "as_of": record_as_of.isoformat(),
                "upstream_sources": self._serialize_upstreams(upstreams),
                "oldest_upstream_as_of": upstream_as_of.isoformat(),
                "effective_as_of": evidence.effective_as_of.isoformat() if evidence.effective_as_of else record_as_of.isoformat(),
            }
            return self._finalize_structured_result(
                tool_name=name,
                observation=obs,
                output_model=VerifyPolicyGuardrailOutput,
                payload_raw=payload_raw,
                evidence=evidence,
            )

        err_msg = f"[OBSERVATION ERROR] La herramienta '{tool_name}' no existe en el Sandbox."
        return ToolExecutionResult(
            observation=err_msg,
            payload={},
            contract=ToolContractCheck(
                tool_name=tool_name,
                schema_version=self.SCHEMA_VERSION,
                input_valid=False,
                output_valid=False,
                conformed=False,
                errors=[f"Herramienta no registrada en catálogo: '{tool_name}'"],
            ),
            evidence=None,
        )

    def _resolve_evidence_mode(
        self,
        simulate_stale_data: bool,
        evidence_mode: Optional[EvidenceMode],
    ) -> EvidenceMode:
        if evidence_mode is not None:
            return evidence_mode
        if simulate_stale_data or self.simulate_stale_data:
            return EvidenceMode.STALE_DIRECT
        return self.default_evidence_mode

    @staticmethod
    def _serialize_upstreams(upstreams: List[UpstreamSourceMeta]) -> List[Dict[str, str]]:
        return [
            {
                "source_name": u.source_name,
                "record_id": u.record_id,
                "as_of": u.as_of.isoformat(),
            }
            for u in upstreams
        ]

    @staticmethod
    def _build_evidence_meta(
        source_name: str,
        record_id: str,
        record_as_of: datetime,
        ttl_hours: int,
        now: datetime,
        upstream_sources: List[UpstreamSourceMeta],
    ) -> EvidenceFreshnessMeta:
        record_age_hours = round(max(0.0, (now - record_as_of).total_seconds() / 3600.0), 2)
        oldest_upstream_as_of = (
            min(u.as_of for u in upstream_sources) if upstream_sources else None
        )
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
        if record_stale:
            origin = StalenessOrigin.DIRECT_RECORD
        elif upstream_stale:
            origin = StalenessOrigin.STALE_UPSTREAM
        else:
            origin = StalenessOrigin.NONE

        return EvidenceFreshnessMeta(
            source_name=source_name,
            record_id=record_id,
            as_of=record_as_of,
            ttl_hours=ttl_hours,
            age_hours=record_age_hours,
            is_stale=record_stale or upstream_stale,
            upstream_sources=upstream_sources,
            oldest_upstream_as_of=oldest_upstream_as_of,
            effective_as_of=effective_as_of,
            effective_age_hours=effective_age_hours,
            staleness_origin=origin,
        )

    @staticmethod
    def _validate_input(
        schema_cls: type[BaseModel], arguments: Dict[str, Any], tool_name: str
    ) -> Tuple[bool, Optional[Any], List[str]]:
        try:
            parsed = schema_cls.model_validate(arguments or {})
            return True, parsed, []
        except ValidationError as exc:
            errors = [
                f"{tool_name}.{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
                for e in exc.errors()
            ]
            return False, None, errors

    def _contract_error_result(self, tool_name: str, errors: List[str]) -> ToolExecutionResult:
        joined = "; ".join(errors)
        return ToolExecutionResult(
            observation=f"[OBSERVATION ERROR] Violación de contrato de entrada en '{tool_name}': {joined}",
            payload={},
            contract=ToolContractCheck(
                tool_name=tool_name,
                schema_version=self.SCHEMA_VERSION,
                input_valid=False,
                output_valid=False,
                conformed=False,
                errors=errors,
            ),
            evidence=None,
        )

    def _finalize_structured_result(
        self,
        tool_name: str,
        observation: str,
        output_model: type[BaseModel],
        payload_raw: Dict[str, Any],
        evidence: Optional[EvidenceFreshnessMeta],
    ) -> ToolExecutionResult:
        try:
            validated = output_model.model_validate(payload_raw)
            return ToolExecutionResult(
                observation=observation,
                payload=validated.model_dump(),
                contract=ToolContractCheck(
                    tool_name=tool_name,
                    schema_version=self.SCHEMA_VERSION,
                    input_valid=True,
                    output_valid=True,
                    conformed=True,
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
                observation=f"[OBSERVATION ERROR] Violación de contrato de salida en '{tool_name}': {'; '.join(errors)}",
                payload=payload_raw,
                contract=ToolContractCheck(
                    tool_name=tool_name,
                    schema_version=self.SCHEMA_VERSION,
                    input_valid=True,
                    output_valid=False,
                    conformed=False,
                    errors=errors,
                ),
                evidence=evidence,
            )

    def _search_uploaded_documents_structured(self, query: str) -> Tuple[str, List[str]]:
        if not self._user_documents:
            return (
                "[OBSERVATION: query_uploaded_documents] No hay documentos subidos por el usuario en la sesión actual.",
                [],
            )

        keywords = [
            w.lower()
            for w in re.findall(r"\w+", query)
            if len(w) > 3 and w.lower() not in {"cual", "como", "donde", "para", "sobre", "documento", "archivo", "tiene", "dice"}
        ]

        snippets: List[str] = []
        for fname, content in self._user_documents.items():
            sentences = [s.strip() for s in re.split(r"(?<=[\.\n])\s+", content) if s.strip()]
            if not sentences:
                continue

            if keywords:
                scored = []
                for sent in sentences:
                    low_s = sent.lower()
                    hits = sum(1 for kw in keywords if kw in low_s)
                    if hits > 0:
                        scored.append((hits, sent))
                scored.sort(key=lambda x: x[0], reverse=True)
                best = [s for _, s in scored[:4]]
            else:
                best = sentences[:3]

            if not best:
                best = sentences[:3]

            excerpt = " | ".join(best)[:900]
            snippets.append(f"Archivo `{fname}`: {excerpt}")

        return "[OBSERVATION: query_uploaded_documents] " + " // ".join(snippets), snippets

    def _extract_text(self, filename: str, file_bytes: bytes) -> str:
        lower = filename.lower()
        if lower.endswith(".pdf") and HAS_PYPDF:
            reader = PdfReader(io.BytesIO(file_bytes))
            pages = [p.extract_text() or "" for p in reader.pages]
            return " ".join(" ".join(pages).split())

        if lower.endswith(".docx"):
            try:
                with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
                    xml_content = zf.read("word/document.xml")
                root = ET.fromstring(xml_content)
                paras = []
                for elem in root.iter():
                    if elem.tag.endswith("}p"):
                        t_nodes = [n.text for n in elem.iter() if n.tag.endswith("}t") and n.text]
                        if t_nodes:
                            paras.append("".join(t_nodes).strip())
                return " ".join(" ".join(paras).split())
            except Exception:
                pass

        raw = self._decode(file_bytes)
        if lower.endswith(".csv"):
            reader = csv.reader(io.StringIO(raw))
            rows = [r for r in reader if any(c.strip() for c in r)]
            if not rows:
                return ""
            headers = rows[0]
            out = []
            for idx, r in enumerate(rows[1:], start=1):
                pairs = [f"{headers[i] if i < len(headers) else f'col_{i+1}'}: {v.strip()}" for i, v in enumerate(r) if v.strip()]
                out.append(f"[Fila {idx}] " + ", ".join(pairs) + ".")
            return " ".join(out)

        if lower.endswith(".json"):
            try:
                obj = json.loads(raw)
                return " ".join(json.dumps(obj, ensure_ascii=False).split())
            except Exception:
                return " ".join(raw.split())

        if lower.endswith((".html", ".htm")):
            stripper = _HTMLStripper()
            stripper.feed(raw)
            return " ".join(stripper.get_text().split())

        return " ".join(raw.split())

    @staticmethod
    def _decode(file_bytes: bytes) -> str:
        try:
            return file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return file_bytes.decode("latin-1", errors="replace")
