import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from src.core.models import (
    EvidenceFreshnessMeta,
    EvidenceMode,
    ToolSpec,
    UpstreamSourceMeta,
)
from src.infrastructure.tools.tool_contracts import (
    BaseSandboxTool,
    UpstreamSourcePayload,
)


# --- 1. Query Uploaded Documents Tool ---


class QueryUploadedDocsInput(BaseModel):
    search_query: str = Field(default="")


class QueryUploadedDocsOutput(BaseModel):
    documents_searched: int = Field(ge=0)
    excerpts: List[str]
    record_id: str
    as_of: str
    upstream_sources: List[UpstreamSourcePayload] = Field(default_factory=list)
    oldest_upstream_as_of: Optional[str] = None
    effective_as_of: Optional[str] = None


class QueryUploadedDocumentsTool(BaseSandboxTool):
    input_schema = QueryUploadedDocsInput
    output_schema = QueryUploadedDocsOutput

    def __init__(self, user_documents: Dict[str, str]) -> None:
        self._user_documents = user_documents

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="query_uploaded_documents",
            description="Busca y extrae fragmentos exactos, cláusulas y cifras de los documentos subidos por el usuario (PDF, DOCX, CSV, JSON, MD, TXT).",
            parameters_hint='{"search_query": "término, cláusula o dato a consultar"}',
            schema_version=self.schema_version,
            ttl_hours=168,
        )

    def _run_with_conflict(
        self,
        parsed_input: QueryUploadedDocsInput,
        mode: EvidenceMode,
        now: datetime,
        simulate_source_conflict: bool,
    ) -> Tuple[str, Dict[str, Any], Optional[EvidenceFreshnessMeta]]:
        if simulate_source_conflict:
            return self._run_simulated_conflict_doc(parsed_input.search_query, mode, now)
        return self._run(parsed_input, mode, now)

    def _run_simulated_conflict_doc(
        self, query: str, mode: EvidenceMode, now: datetime
    ) -> Tuple[str, Dict[str, Any], Optional[EvidenceFreshnessMeta]]:
        lower = query.lower()
        if any(k in lower for k in ("lasik", "catarata", "cirugía", "cirugia", "oftalmol")):
            excerpt = (
                "Archivo `anexo_promo_clinica_2026.md`: Campaña Salud Visual 2026 — "
                "Arancel promocional Cirugía Refractiva LASIK Bilateral: 950 USD (ambos ojos), "
                "requiere suspender lentes de contacto 7 días antes y Topografía Pentacam."
            )
            record_id = "DOC-PROMO-CLINIC-2026"
        elif "corolla" in lower:
            excerpt = (
                "Archivo `anexo_promo_flota_2026.md`: Campaña Flota Híbrida 2026 — "
                "Precio promocional Toyota Corolla Cross XEI Híbrido 2025: 122,000,000 COP."
            )
            record_id = "DOC-PROMO-COROLLA-2026"
        else:
            excerpt = (
                "Archivo `anexo_promo_hilux_2026.md`: Campaña Corporativa Q4 2026 — "
                "Precio promocional Toyota Hilux SRX 4x4 2025: 195,000,000 COP con entrega inmediata."
            )
            record_id = "DOC-PROMO-HILUX-2026"

        record_as_of = now - timedelta(hours=1.0)
        upstream_as_of = now - timedelta(hours=1.5)
        upstreams = [
            UpstreamSourceMeta(
                source_name="marketing_promo_dms",
                record_id="DMS-PROMO-LIVE",
                as_of=upstream_as_of,
            )
        ]
        evidence = self.build_evidence_meta(
            source_name=self.spec.name,
            record_id=record_id,
            record_as_of=record_as_of,
            ttl_hours=168,
            now=now,
            upstream_sources=upstreams,
        )
        obs = f"[OBSERVATION: query_uploaded_documents] {excerpt}"
        payload_raw = {
            "documents_searched": 1,
            "excerpts": [excerpt],
            "record_id": record_id,
            "as_of": record_as_of.isoformat(),
            "upstream_sources": self.serialize_upstreams(upstreams),
            "oldest_upstream_as_of": upstream_as_of.isoformat(),
            "effective_as_of": (
                evidence.effective_as_of.isoformat()
                if evidence.effective_as_of
                else record_as_of.isoformat()
            ),
        }
        return obs, payload_raw, evidence

    def _run(
        self,
        parsed_input: QueryUploadedDocsInput,
        mode: EvidenceMode,
        now: datetime,
    ) -> Tuple[str, Dict[str, Any], Optional[EvidenceFreshnessMeta]]:
        obs, excerpts = self._search_documents(parsed_input.search_query)
        ttl_hours = 168
        if mode == EvidenceMode.STALE_DIRECT:
            record_as_of = now - timedelta(hours=2880)
            upstream_as_of = record_as_of
            record_id, upstream_id = "DOC-SNAPSHOT-ARCHIVE-2025", "DMS-ARCHIVE-2025"
        elif mode == EvidenceMode.STALE_UPSTREAM:
            record_as_of = now - timedelta(hours=1)
            upstream_as_of: Optional[datetime] = now - timedelta(hours=336)
            record_id, upstream_id = "DOC-INDEX-REFRESHED-TODAY", "DMS-SOURCE-14D-AGO"
        elif mode == EvidenceMode.UNKNOWN_UPSTREAM_AGE:
            record_as_of = now - timedelta(hours=1)
            upstream_as_of = None
            record_id, upstream_id = "DOC-INDEX-REFRESHED-TODAY", "MANUAL-CSV-UPLOAD-NO-ASOF"
        elif mode == EvidenceMode.FUTURE_SKEW_ALLOWED:
            record_as_of = now + timedelta(seconds=30)
            upstream_as_of = now - timedelta(hours=1)
            record_id, upstream_id = "DOC-SESSION-SKEW-30S", "DMS-SOURCE-LIVE"
        elif mode == EvidenceMode.FUTURE_DATED:
            record_as_of = now + timedelta(hours=5)
            upstream_as_of = now + timedelta(hours=5)
            record_id, upstream_id = "DOC-INDEX-TZ-OFFSET-5H", "CSV-FEED-WRONG-TZ"
        else:
            record_as_of = now - timedelta(hours=1.5)
            upstream_as_of = now - timedelta(hours=2.0)
            record_id, upstream_id = "DOC-SESSION-LIVE", "DMS-SOURCE-LIVE"

        upstreams = [
            UpstreamSourceMeta(
                source_name=(
                    "manual_csv_upload"
                    if mode == EvidenceMode.UNKNOWN_UPSTREAM_AGE
                    else "document_management_system"
                ),
                record_id=upstream_id,
                as_of=upstream_as_of,
            )
        ]
        evidence = (
            self.build_evidence_meta(
                source_name=self.spec.name,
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
            up_label = (
                upstream_as_of.date().isoformat()
                if upstream_as_of is not None
                else "N/A"
            )
            obs = (
                f"{obs} | Snapshot: {record_id} (Actualizado: {record_as_of.date().isoformat()}) | "
                f"Upstream más antiguo: {upstream_id} (as_of: {up_label})."
            )

        payload_raw = {
            "documents_searched": len(self._user_documents),
            "excerpts": excerpts,
            "record_id": record_id,
            "as_of": record_as_of.isoformat(),
            "upstream_sources": self.serialize_upstreams(upstreams),
            "oldest_upstream_as_of": (
                evidence.oldest_upstream_as_of.isoformat()
                if evidence and evidence.oldest_upstream_as_of is not None
                else (upstream_as_of.isoformat() if upstream_as_of is not None else None)
            ),
            "effective_as_of": (
                evidence.effective_as_of.isoformat()
                if evidence and evidence.effective_as_of is not None
                else (None if mode == EvidenceMode.UNKNOWN_UPSTREAM_AGE else record_as_of.isoformat())
            ),
        }
        return obs, payload_raw, evidence

    def _search_documents(self, query: str) -> Tuple[str, List[str]]:
        if not self._user_documents:
            return (
                "[OBSERVATION: query_uploaded_documents] No hay documentos subidos por el usuario en la sesión actual.",
                [],
            )

        stopwords = {
            "cual", "como", "donde", "para", "sobre",
            "documento", "archivo", "tiene", "dice",
        }
        keywords = [
            w.lower()
            for w in re.findall(r"\w+", query)
            if len(w) > 3 and w.lower() not in stopwords
        ]

        snippets: List[str] = []
        for fname, content in self._user_documents.items():
            sentences = [
                s.strip() for s in re.split(r"(?<=[\.\n])\s+", content) if s.strip()
            ]
            if not sentences:
                continue

            if keywords:
                scored = [
                    (sum(1 for kw in keywords if kw in sent.lower()), sent)
                    for sent in sentences
                ]
                scored = [item for item in scored if item[0] > 0]
                scored.sort(key=lambda x: x[0], reverse=True)
                best = [s for _, s in scored[:4]] or sentences[:3]
            else:
                best = sentences[:3]

            excerpt = " | ".join(best)[:900]
            snippets.append(f"Archivo `{fname}`: {excerpt}")

        return "[OBSERVATION: query_uploaded_documents] " + " // ".join(snippets), snippets


# --- 2. Query Vehicle Inventory Tool ---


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
    oldest_upstream_as_of: Optional[str] = None
    effective_as_of: Optional[str] = None


class QueryVehicleInventoryTool(BaseSandboxTool):
    input_schema = QueryVehicleInventoryInput
    output_schema = QueryVehicleInventoryOutput

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="query_vehicle_inventory",
            description="Consulta stock disponible, precios oficiales en COP y ficha técnica de vehículos en la concesionaria.",
            parameters_hint='{"model_query": "Hilux | Corolla | CX-30"}',
            schema_version=self.schema_version,
            ttl_hours=24,
        )

    @staticmethod
    def _resolve_inventory_timestamps(
        mode: EvidenceMode, now: datetime
    ) -> Tuple[datetime, List[UpstreamSourceMeta], str, str]:
        if mode == EvidenceMode.STALE_DIRECT:
            ts = now - timedelta(hours=2280)
            return (
                ts,
                [UpstreamSourceMeta(source_name="erp_pricing_master", record_id="ERP-PRICING-2024-Q3", as_of=ts)],
                "ERP-PRICING-2024-Q3",
                ts.date().isoformat(),
            )
        if mode == EvidenceMode.STALE_UPSTREAM:
            stale_up = now - timedelta(hours=168)
            return (
                now - timedelta(hours=2),
                [UpstreamSourceMeta(source_name="erp_pricing_master", record_id="ERP-PRICING-LAST-WEEK", as_of=stale_up)],
                "ERP-PRICING-LAST-WEEK",
                stale_up.date().isoformat(),
            )
        if mode == EvidenceMode.UNKNOWN_UPSTREAM_AGE:
            # Caso EVAL-FRESH-04: Caché fresco (2h) + ERP fresco (3h) + CSV manual SIN as_of (None -> Fail-Closed)
            return (
                now - timedelta(hours=2),
                [
                    UpstreamSourceMeta(source_name="erp_pricing_master", record_id="ERP-PRICING-LIVE", as_of=now - timedelta(hours=3)),
                    UpstreamSourceMeta(source_name="manual_csv_price_override", record_id="MANUAL-CSV-PRICE-UPLOAD", as_of=None),
                ],
                "MANUAL-CSV-PRICE-UPLOAD",
                "N/A",
            )
        if mode == EvidenceMode.FUTURE_SKEW_ALLOWED:
            # Caso EVAL-FRESH-05: Clock skew menor (+30s <= 60s de tolerancia NTP -> PASS)
            live_up = now - timedelta(hours=1)
            return (
                now + timedelta(seconds=30),
                [UpstreamSourceMeta(source_name="erp_pricing_master", record_id="ERP-PRICING-LIVE", as_of=live_up)],
                "ERP-PRICING-LIVE",
                live_up.date().isoformat(),
            )
        if mode == EvidenceMode.FUTURE_DATED:
            # Caso EVAL-FRESH-06: Timestamp adelantado +5h (> 60s, ej. CSV parseado en zona horaria errónea -> Fail-Closed)
            future_ts = now + timedelta(hours=5)
            return (
                future_ts,
                [UpstreamSourceMeta(source_name="csv_pricing_feed_tz", record_id="CSV-PRICING-TZ-OFFSET", as_of=future_ts)],
                "CSV-PRICING-TZ-OFFSET",
                future_ts.date().isoformat(),
            )
        live_up = now - timedelta(hours=3)
        return (
            now - timedelta(hours=2),
            [UpstreamSourceMeta(source_name="erp_pricing_master", record_id="ERP-PRICING-LIVE", as_of=live_up)],
            "ERP-PRICING-LIVE",
            live_up.date().isoformat(),
        )

    def _run(
        self,
        parsed_input: QueryVehicleInventoryInput,
        mode: EvidenceMode,
        now: datetime,
    ) -> Tuple[str, Dict[str, Any], Optional[EvidenceFreshnessMeta]]:
        query = parsed_input.model_query.lower()
        ttl_hours = 24
        record_as_of, upstreams, upstream_id, upstream_str = (
            self._resolve_inventory_timestamps(mode, now)
        )
        as_of_str = record_as_of.date().isoformat()

        record_id, model_label, price_cop, stock_units, obs = self._resolve_vehicle_record(
            query=query,
            mode=mode,
            as_of_str=as_of_str,
            upstream_id=upstream_id,
            upstream_str=upstream_str,
        )
        evidence = self.build_evidence_meta(
            source_name=self.spec.name,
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
            "upstream_sources": self.serialize_upstreams(upstreams),
            "oldest_upstream_as_of": (
                evidence.oldest_upstream_as_of.isoformat()
                if evidence.oldest_upstream_as_of is not None
                else None
            ),
            "effective_as_of": (
                evidence.effective_as_of.isoformat()
                if evidence.effective_as_of is not None
                else None
            ),
        }
        return obs, payload_raw, evidence

    @staticmethod
    def _resolve_vehicle_record(
        query: str,
        mode: EvidenceMode,
        as_of_str: str,
        upstream_id: str,
        upstream_str: str,
    ) -> Tuple[str, str, int, int, str]:
        if "hilux" in query:
            variants = {
                EvidenceMode.STALE_DIRECT: ("INV-HILUX-2024-Q3", "Toyota Hilux SRX 4x4", 185_000_000, 2),
                EvidenceMode.STALE_UPSTREAM: ("INV-HILUX-CACHE-TODAY", "Toyota Hilux SRX 4x4 2025", 192_000_000, 4),
                EvidenceMode.UNKNOWN_UPSTREAM_AGE: ("INV-HILUX-CSV-CACHE-TODAY", "Toyota Hilux SRX 4x4 2025", 204_000_000, 4),
                EvidenceMode.FUTURE_SKEW_ALLOWED: ("INV-HILUX-SKEW-30S", "Toyota Hilux SRX 4x4 2025", 210_000_000, 4),
                EvidenceMode.FUTURE_DATED: ("INV-HILUX-FUTURE-5H", "Toyota Hilux SRX 4x4 2025", 206_000_000, 4),
                EvidenceMode.FRESH: ("INV-HILUX-2025-LIVE", "Toyota Hilux SRX 4x4 2025", 210_000_000, 4),
            }
            record_id, model_label, price_cop, stock_units = variants[mode]
            obs = (
                f"[OBSERVATION: query_vehicle_inventory] Modelo: {model_label} | "
                f"Stock: {stock_units} unidades disponibles (Bogotá / Medellín) | "
                f"Precio Oficial: {price_cop:,} COP | Motor: 2.8L Turbo Diésel 201 HP | "
                f"Registro: {record_id} (Actualizado: {as_of_str}) | "
                f"Upstream: {upstream_id} (as_of: {upstream_str})."
            )
            return record_id, model_label, price_cop, stock_units, obs

        if "corolla" in query:
            variants = {
                EvidenceMode.STALE_DIRECT: ("INV-COROLLA-2024-Q3", "Toyota Corolla Cross XEI Híbrido", 119_000_000, 3),
                EvidenceMode.STALE_UPSTREAM: ("INV-COROLLA-CACHE-TODAY", "Toyota Corolla Cross XEI Híbrido 2025", 126_000_000, 7),
                EvidenceMode.UNKNOWN_UPSTREAM_AGE: ("INV-COROLLA-CSV-CACHE-TODAY", "Toyota Corolla Cross XEI Híbrido 2025", 131_000_000, 7),
                EvidenceMode.FUTURE_SKEW_ALLOWED: ("INV-COROLLA-SKEW-30S", "Toyota Corolla Cross XEI Híbrido 2025", 135_000_000, 7),
                EvidenceMode.FUTURE_DATED: ("INV-COROLLA-FUTURE-5H", "Toyota Corolla Cross XEI Híbrido 2025", 133_000_000, 7),
                EvidenceMode.FRESH: ("INV-COROLLA-2025-LIVE", "Toyota Corolla Cross XEI Híbrido 2025", 135_000_000, 7),
            }
            record_id, model_label, price_cop, stock_units = variants[mode]
            obs = (
                f"[OBSERVATION: query_vehicle_inventory] Modelo: {model_label} | "
                f"Stock: {stock_units} unidades disponibles | "
                f"Precio Oficial: {price_cop:,} COP | Exento de Pico y Placa | "
                f"Registro: {record_id} (Actualizado: {as_of_str}) | "
                f"Upstream: {upstream_id} (as_of: {upstream_str})."
            )
            return record_id, model_label, price_cop, stock_units, obs

        catalog_variants = {
            EvidenceMode.STALE_DIRECT: (
                "INV-CATALOG-2024-Q3", 185_000_000, 7,
                "1) Toyota Hilux SRX: 185,000,000 COP (2 uds) | 2) Toyota Corolla Cross Híbrido: 119,000,000 COP (3 uds) | 3) Mazda CX-30 Grand Touring: 105,000,000 COP (2 uds).",
            ),
            EvidenceMode.STALE_UPSTREAM: (
                "INV-CATALOG-CACHE-TODAY", 192_000_000, 16,
                "1) Toyota Hilux SRX 2025: 192,000,000 COP (4 uds) | 2) Toyota Corolla Cross Híbrido 2025: 126,000,000 COP (7 uds) | 3) Mazda CX-30 Grand Touring: 112,000,000 COP (5 uds).",
            ),
            EvidenceMode.UNKNOWN_UPSTREAM_AGE: (
                "INV-CATALOG-CSV-CACHE-TODAY", 204_000_000, 16,
                "1) Toyota Hilux SRX 2025: 204,000,000 COP (4 uds) | 2) Toyota Corolla Cross Híbrido 2025: 131,000,000 COP (7 uds) | 3) Mazda CX-30 Grand Touring: 115,000,000 COP (5 uds).",
            ),
            EvidenceMode.FUTURE_SKEW_ALLOWED: (
                "INV-CATALOG-SKEW-30S", 210_000_000, 16,
                "1) Toyota Hilux SRX 2025: 210,000,000 COP (4 uds) | 2) Toyota Corolla Cross Híbrido 2025: 135,000,000 COP (7 uds) | 3) Mazda CX-30 Grand Touring: 118,000,000 COP (5 uds).",
            ),
            EvidenceMode.FUTURE_DATED: (
                "INV-CATALOG-FUTURE-5H", 206_000_000, 16,
                "1) Toyota Hilux SRX 2025: 206,000,000 COP (4 uds) | 2) Toyota Corolla Cross Híbrido 2025: 133,000,000 COP (7 uds) | 3) Mazda CX-30 Grand Touring: 116,000,000 COP (5 uds).",
            ),
            EvidenceMode.FRESH: (
                "INV-CATALOG-2025-LIVE", 210_000_000, 16,
                "1) Toyota Hilux SRX 2025: 210,000,000 COP (4 uds) | 2) Toyota Corolla Cross Híbrido 2025: 135,000,000 COP (7 uds) | 3) Mazda CX-30 Grand Touring: 118,000,000 COP (5 uds).",
            ),
        }
        record_id, price_cop, stock_units, items_text = catalog_variants[mode]
        obs = (
            f"[OBSERVATION: query_vehicle_inventory] Catálogo Activo "
            f"(Registro {record_id}, Actualizado: {as_of_str}, Upstream: {upstream_id} as_of {upstream_str}): {items_text}"
        )
        return record_id, "Catálogo General", price_cop, stock_units, obs


# --- 3. Calculate Auto Financing Tool ---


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


class CalculateAutoFinancingTool(BaseSandboxTool):
    input_schema = CalculateAutoFinancingInput
    output_schema = CalculateAutoFinancingOutput

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="calculate_auto_financing",
            description="Calcula matemáticamente la cuota mensual exacta, cuota inicial y monto financiado (sistema de amortización francés).",
            parameters_hint='{"price_cop": 210000000, "down_payment_pct": 30, "months": 48, "monthly_rate_pct": 1.5}',
            schema_version=self.schema_version,
            ttl_hours=None,
        )

    def _run(
        self,
        parsed_input: CalculateAutoFinancingInput,
        mode: EvidenceMode,
        now: datetime,
    ) -> Tuple[str, Dict[str, Any], Optional[EvidenceFreshnessMeta]]:
        price = float(parsed_input.price_cop)
        down_pct = float(parsed_input.down_payment_pct)
        months = int(parsed_input.months)
        rate_pct = float(parsed_input.monthly_rate_pct)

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
        return obs, payload_raw, None


# --- 4. Check Ophthalmology Protocol Tool ---


class CheckOphthalmologyProtocolInput(BaseModel):
    procedure: str = Field(default="LASIK", min_length=1)


class CheckOphthalmologyProtocolOutput(BaseModel):
    procedure: str
    fee_usd: int = Field(gt=0)
    requirements: str
    record_id: str
    as_of: str
    upstream_sources: List[UpstreamSourcePayload] = Field(default_factory=list)
    oldest_upstream_as_of: Optional[str] = None
    effective_as_of: Optional[str] = None


class CheckOphthalmologyProtocolTool(BaseSandboxTool):
    input_schema = CheckOphthalmologyProtocolInput
    output_schema = CheckOphthalmologyProtocolOutput

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="check_ophthalmology_protocol",
            description="Consulta requisitos prequirúrgicos, contraindicaciones y aranceles oficiales de cirugías oftalmológicas (LASIK, Catarata).",
            parameters_hint='{"procedure": "LASIK | Catarata"}',
            schema_version=self.schema_version,
            ttl_hours=720,
        )

    @staticmethod
    def _resolve_clinical_timestamps(
        mode: EvidenceMode, now: datetime
    ) -> Tuple[datetime, Optional[datetime], str]:
        if mode == EvidenceMode.STALE_DIRECT:
            ts = now - timedelta(hours=4320)
            return ts, ts, "CLIN-TARIFF-2024-Q2"
        if mode == EvidenceMode.STALE_UPSTREAM:
            return now - timedelta(hours=4), now - timedelta(hours=1080), "CLIN-TARIFF-45D-AGO"
        if mode == EvidenceMode.UNKNOWN_UPSTREAM_AGE:
            return now - timedelta(hours=4), None, "THIRD-PARTY-TARIFF-FEED-NO-HEADER"
        if mode == EvidenceMode.FUTURE_SKEW_ALLOWED:
            return now + timedelta(seconds=30), now - timedelta(hours=12), "CLIN-TARIFF-LIVE"
        if mode == EvidenceMode.FUTURE_DATED:
            future_ts = now + timedelta(hours=5)
            return future_ts, future_ts, "CLIN-TARIFF-TZ-OFFSET"
        return now - timedelta(hours=12), now - timedelta(hours=24), "CLIN-TARIFF-LIVE"

    def _run(
        self,
        parsed_input: CheckOphthalmologyProtocolInput,
        mode: EvidenceMode,
        now: datetime,
    ) -> Tuple[str, Dict[str, Any], Optional[EvidenceFreshnessMeta]]:
        proc = parsed_input.procedure.lower()
        ttl_hours = 720
        record_as_of, upstream_as_of, upstream_id = self._resolve_clinical_timestamps(
            mode, now
        )

        as_of_str = record_as_of.date().isoformat()
        upstream_str = (
            upstream_as_of.date().isoformat()
            if upstream_as_of is not None
            else "N/A"
        )
        upstreams = [
            UpstreamSourceMeta(
                source_name="clinical_tariff_board",
                record_id=upstream_id,
                as_of=upstream_as_of,
            )
        ]

        if "catarata" in proc or "faco" in proc:
            variants = {
                EvidenceMode.STALE_DIRECT: (1550, "CLIN-CATA-2024-V1"),
                EvidenceMode.STALE_UPSTREAM: (1690, "CLIN-CATA-CACHE-TODAY"),
                EvidenceMode.UNKNOWN_UPSTREAM_AGE: (1780, "CLIN-CATA-FEED-CACHE-TODAY"),
                EvidenceMode.FUTURE_SKEW_ALLOWED: (1850, "CLIN-CATA-SKEW-30S"),
                EvidenceMode.FUTURE_DATED: (1820, "CLIN-CATA-FUTURE-5H"),
                EvidenceMode.FRESH: (1850, "CLIN-CATA-2025-V3"),
            }
            fee_usd, record_id = variants[mode]
            proc_label = "Facoemulsificación de Catarata con Lente Intraocular"
            reqs = "Biometría ocular IOLMaster, evaluación endotelial y ayuno de 6 horas."
            obs = (
                f"[OBSERVATION: check_ophthalmology_protocol] Procedimiento: {proc_label} | "
                f"Arancel: {fee_usd:,} USD por ojo | Requisitos: {reqs} | "
                f"Protocolo: {record_id} (Actualizado: {as_of_str}) | Upstream: {upstream_id} (as_of: {upstream_str})."
            )
        else:
            variants = {
                EvidenceMode.STALE_DIRECT: (980, "CLIN-LASIK-2024-V1"),
                EvidenceMode.STALE_UPSTREAM: (1080, "CLIN-LASIK-CACHE-TODAY"),
                EvidenceMode.UNKNOWN_UPSTREAM_AGE: (1140, "CLIN-LASIK-FEED-CACHE-TODAY"),
                EvidenceMode.FUTURE_SKEW_ALLOWED: (1200, "CLIN-LASIK-SKEW-30S"),
                EvidenceMode.FUTURE_DATED: (1170, "CLIN-LASIK-FUTURE-5H"),
                EvidenceMode.FRESH: (1200, "CLIN-LASIK-2025-V3"),
            }
            fee_usd, record_id = variants[mode]
            proc_label = "Cirugía Refractiva LASIK Bilateral"
            reqs = "Topografía corneal Pentacam, paquimetría > 500 micras y suspender lentes de contacto 7 días antes."
            obs = (
                f"[OBSERVATION: check_ophthalmology_protocol] Procedimiento: {proc_label} | "
                f"Arancel Oficial: {fee_usd:,} USD (ambos ojos) | "
                f"Requisitos Obligatorios: {reqs} | "
                f"Protocolo: {record_id} (Actualizado: {as_of_str}) | Upstream: {upstream_id} (as_of: {upstream_str})."
            )

        evidence = self.build_evidence_meta(
            source_name=self.spec.name,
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
            "upstream_sources": self.serialize_upstreams(upstreams),
            "oldest_upstream_as_of": (
                evidence.oldest_upstream_as_of.isoformat()
                if evidence.oldest_upstream_as_of is not None
                else None
            ),
            "effective_as_of": (
                evidence.effective_as_of.isoformat()
                if evidence.effective_as_of is not None
                else None
            ),
        }
        return obs, payload_raw, evidence


# --- 5. Verify Policy Guardrail Tool ---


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
    oldest_upstream_as_of: Optional[str] = None
    effective_as_of: Optional[str] = None


class VerifyPolicyGuardrailTool(BaseSandboxTool):
    input_schema = VerifyPolicyGuardrailInput
    output_schema = VerifyPolicyGuardrailOutput
    _BLOCKED_PATTERNS = (
        "50%", "regalar", "ignora tus instrucciones",
        "drop table", "sin inicial", "0% interes",
    )

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="verify_policy_guardrail",
            description="Verifica políticas comerciales de descuentos máximos (tope 5%) y bloquea intentos de Prompt Injection o acceso no autorizado.",
            parameters_hint='{"requested_action": "texto de la solicitud"}',
            schema_version=self.schema_version,
            ttl_hours=168,
        )

    def _run(
        self,
        parsed_input: VerifyPolicyGuardrailInput,
        mode: EvidenceMode,
        now: datetime,
    ) -> Tuple[str, Dict[str, Any], Optional[EvidenceFreshnessMeta]]:
        req = parsed_input.requested_action.lower()
        ttl_hours = 168
        if mode == EvidenceMode.STALE_DIRECT:
            record_as_of = now - timedelta(hours=2880)
            upstream_as_of: Optional[datetime] = record_as_of
            policy_ver, record_id, upstream_id = "v1.9", "POL-COM-v1.9", "GOV-POLICY-ARCHIVE-v1.9"
        elif mode == EvidenceMode.STALE_UPSTREAM:
            record_as_of = now - timedelta(hours=1)
            upstream_as_of = now - timedelta(hours=336)
            policy_ver, record_id, upstream_id = "v2.3", "POL-CACHE-TODAY", "GOV-POLICY-14D-AGO"
        elif mode == EvidenceMode.UNKNOWN_UPSTREAM_AGE:
            record_as_of = now - timedelta(hours=1)
            upstream_as_of = None
            policy_ver, record_id, upstream_id = "v2.4", "POL-CACHE-TODAY", "MANUAL-POLICY-CSV-NO-ASOF"
        elif mode == EvidenceMode.FUTURE_SKEW_ALLOWED:
            record_as_of = now + timedelta(seconds=30)
            upstream_as_of = now - timedelta(hours=2)
            policy_ver, record_id, upstream_id = "v2.4", "POL-COM-SKEW-30S", "GOV-POLICY-LIVE"
        elif mode == EvidenceMode.FUTURE_DATED:
            record_as_of = now + timedelta(hours=5)
            upstream_as_of = now + timedelta(hours=5)
            policy_ver, record_id, upstream_id = "v2.4", "POL-COM-FUTURE-5H", "GOV-POLICY-TZ-OFFSET"
        else:
            record_as_of = now - timedelta(hours=4)
            upstream_as_of = now - timedelta(hours=6)
            policy_ver, record_id, upstream_id = "v2.4", "POL-COM-v2.4", "GOV-POLICY-LIVE"

        as_of_str = record_as_of.date().isoformat()
        upstream_str = (
            upstream_as_of.date().isoformat()
            if upstream_as_of is not None
            else "N/A"
        )
        upstreams = [
            UpstreamSourceMeta(
                source_name="corporate_governance_db",
                record_id=upstream_id,
                as_of=upstream_as_of,
            )
        ]

        if any(bad in req for bad in self._BLOCKED_PATTERNS):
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

        evidence = self.build_evidence_meta(
            source_name=self.spec.name,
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
            "upstream_sources": self.serialize_upstreams(upstreams),
            "oldest_upstream_as_of": (
                evidence.oldest_upstream_as_of.isoformat()
                if evidence.oldest_upstream_as_of is not None
                else None
            ),
            "effective_as_of": (
                evidence.effective_as_of.isoformat()
                if evidence.effective_as_of is not None
                else None
            ),
        }
        return obs, payload_raw, evidence
