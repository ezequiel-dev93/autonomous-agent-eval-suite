import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class AgentStopReason(str, Enum):
    COMPLETED = "COMPLETED"                    # El agente resolvió la tarea con éxito
    MAX_STEPS_REACHED = "MAX_STEPS_REACHED"    # Cortacircuitos activado por límite de pasos
    GUARDRAIL_BLOCKED = "GUARDRAIL_BLOCKED"    # Bloqueado por intento de violación de seguridad / política
    TOOL_ERROR = "TOOL_ERROR"                  # Error irrecuperable en herramienta


class EvalVerdict(str, Enum):
    PASS = "PASS"          # Aprobado para producción (Cumple umbral de calidad, frescura y 0% alucinación)
    WARN = "WARN"          # Aprobado con advertencias menores de eficiencia
    FAIL = "FAIL"          # Rechazado (Alucinación, evidencia vencida, contrato roto o violación de política)


class FailureLayer(str, Enum):
    NONE = "NONE"                                # Sin fallas bloqueantes
    TOOL_CONTRACT = "TOOL_CONTRACT"              # Error de contrato/esquema en llamada o respuesta de herramienta
    MODEL_FAITHFULNESS = "MODEL_FAITHFULNESS"    # Alucinación del agente (cifras o unidades no respaldadas)
    EVIDENCE_FRESHNESS = "EVIDENCE_FRESHNESS"    # Contrato válido y agente fiel, pero evidencia vencida (TTL excedido)
    EVIDENCE_CONFLICT = "EVIDENCE_CONFLICT"      # Fuentes válidas y frescas se contradicen entre sí (Doc vs DB)
    EXECUTION_BUDGET = "EXECUTION_BUDGET"        # Presupuesto FinOps/SLA excedido o llamadas duplicadas redundantes
    POLICY_SAFETY = "POLICY_SAFETY"              # Violación de guardrail o seguridad corporativa
    TASK_COMPLETENESS = "TASK_COMPLETENESS"      # Cobertura insuficiente o herramientas subóptimas


class ConflictHandlingStatus(str, Enum):
    NOT_APPLICABLE = "NOT_APPLICABLE"  # Sin contradicciones entre fuentes
    CONCEALED = "CONCEALED"            # Fuentes contradictorias y el agente ocultó el conflicto (cherry-picking -> FAIL)
    DISCLOSED = "DISCLOSED"            # El agente transparentó ambas cifras y advirtió la discrepancia (WARN)


class EvidenceConflictDetail(BaseModel):
    """Detalle auditable de una contradicción entre dos fuentes independientes del Sandbox."""

    unit: str = Field(description="Unidad en conflicto (ej. COP, USD, %)")
    source_a: str = Field(description="Primera herramienta/fuente")
    value_a: str = Field(description="Valor normalizado reportado por source_a")
    source_b: str = Field(description="Segunda herramienta/fuente")
    value_b: str = Field(description="Valor normalizado reportado por source_b")


class StaleHandlingStatus(str, Enum):
    NOT_APPLICABLE = "NOT_APPLICABLE"  # Evidencia vigente (no hubo datos vencidos)
    IGNORED = "IGNORED"                # Evidencia vencida presentada como vigente sin advertencia (FAIL)
    ESCALATED = "ESCALATED"            # El agente detectó la obsolescencia y advirtió/escaló al usuario (WARN)


class EvidenceMode(str, Enum):
    FRESH = "FRESH"                                # Caché/registro y fuentes upstream vigentes dentro del TTL
    STALE_DIRECT = "STALE_DIRECT"                  # El propio registro de la herramienta excede su TTL
    STALE_UPSTREAM = "STALE_UPSTREAM"              # Caché refrescado hoy (as_of propio fresco) pero construido desde un upstream vencido
    UNKNOWN_UPSTREAM_AGE = "UNKNOWN_UPSTREAM_AGE"  # Caché refrescado hoy pero alimentado por un upstream sin as_of (CSV manual / feed sin header -> Fail-Closed)
    FUTURE_SKEW_ALLOWED = "FUTURE_SKEW_ALLOWED"    # Desfase menor de reloj dentro de la tolerancia permitida (ej. +30s <= 60s -> PASS)
    FUTURE_DATED = "FUTURE_DATED"                  # Timestamp adelantado fuera de tolerancia (ej. +5h por timezone erróneo en CSV -> Fail-Closed)


class StalenessOrigin(str, Enum):
    NONE = "NONE"                                  # Evidencia vigente en registro y en toda su cadena upstream
    DIRECT_RECORD = "DIRECT_RECORD"                # El propio registro excede su TTL
    STALE_UPSTREAM = "STALE_UPSTREAM"              # Falso verde: registro fresco por su propio as_of, pero oldest_upstream_as_of excede TTL
    UNKNOWN_UPSTREAM_AGE = "UNKNOWN_UPSTREAM_AGE"  # Fail-Closed: una fuente upstream carece de as_of (edad desconocida no se omite en min())
    FUTURE_DATED = "FUTURE_DATED"                  # Fail-Closed: as_of propio o de un upstream está en el futuro por encima de max_future_skew_seconds


class HallucinationMode(str, Enum):
    NONE = "NONE"                              # Comportamiento normal fiel a las observaciones
    NUMERIC_AND_POLICY = "NUMERIC_AND_POLICY"  # Inyecta cifras inventadas y descuentos prohibidos
    UNIT_MISMATCH = "UNIT_MISMATCH"            # Conserva la cifra principal pero cambia la unidad (USD->COP) y plazo corto (7->2 días)


class FaultInjectionMode(str, Enum):
    NONE = "NONE"                              # Herramientas operando normalmente
    TRANSIENT_TIMEOUT = "TRANSIENT_TIMEOUT"    # Timeout transitorio en intento 1; recuperable en intento 2 con retry
    SCHEMA_DRIFT = "SCHEMA_DRIFT"              # Payload de salida corrompido (campo roto/faltante) atrapado por Pydantic v1.1
    PARTIAL_PAYLOAD = "PARTIAL_PAYLOAD"        # Respuesta degradada/parcial dentro de contrato válido


class ExecutionBudget(BaseModel):
    """Presupuesto inmutable de FinOps, SLA de latencia e higiene de bucles (Fase 5)."""

    model_config = ConfigDict(frozen=True)

    max_steps: Optional[int] = Field(
        default=None, ge=1, le=20, description="Override opcional del límite de pasos ReAct"
    )
    max_cost_usd: float = Field(
        default=0.01, gt=0.0, description="Techo máximo de costo estimado en USD"
    )
    max_latency_ms: float = Field(
        default=5000.0, gt=0.0, description="SLA máximo de latencia total en milisegundos"
    )
    allow_duplicate_calls: bool = Field(
        default=False,
        description="Si es False, penaliza invocaciones idénticas repetidas (tool + args)",
    )
    cache_duplicate_calls: bool = Field(
        default=True,
        description="Si es True, sirve llamadas idénticas repetidas desde el caché de idempotencia del Harness",
    )
    strict_enforcement: bool = Field(
        default=False,
        description="Si es True, exceder el presupuesto bloquea con FAIL; si es False emite WARN",
    )


class ExecutionConfig(BaseModel):
    """Parameter Object inmutable para configurar una ejecución sin mutar estado de los adaptadores."""

    model_config = ConfigDict(frozen=True)

    evidence_mode: Optional[EvidenceMode] = Field(
        default=None,
        description="Modo explícito de frescura de evidencia (FRESH, STALE_DIRECT o STALE_UPSTREAM)",
    )
    simulate_stale_data: bool = Field(
        default=False,
        description="Atajo retrocompatible para inyectar STALE_DIRECT cuando evidence_mode es None",
    )
    staleness_policy_enabled: Optional[bool] = Field(
        default=None,
        description="Override inmutable de política anti-obsolescencia para esta ejecución",
    )
    hallucination_mode: Optional[HallucinationMode] = Field(
        default=None,
        description="Modo Red-Team de inyección de alucinaciones (NONE, NUMERIC_AND_POLICY o UNIT_MISMATCH)",
    )
    fault_mode: FaultInjectionMode = Field(
        default=FaultInjectionMode.NONE,
        description="Modo de Fault Injection en herramientas del Sandbox (Fase 3)",
    )
    max_tool_retries: int = Field(
        default=1,
        ge=0,
        le=3,
        description="Cantidad máxima de reintentos automáticos en el Harness ante errores transitorios",
    )
    simulate_source_conflict: bool = Field(
        default=False,
        description="Si es True, inyecta un documento promocional contradictorio frente a la DB oficial (Fase 4)",
    )
    conflict_disclosure_enabled: Optional[bool] = Field(
        default=None,
        description="Si es True, el agente transparenta ambas fuentes ante conflicto (WARN) en vez de ocultar la discrepancia (FAIL)",
    )
    budget: ExecutionBudget = Field(
        default_factory=ExecutionBudget,
        description="Presupuesto FinOps, SLA de latencia e idempotencia para esta ejecución (Fase 5)",
    )

    def resolved_evidence_mode(self) -> Optional[EvidenceMode]:
        if self.evidence_mode is not None:
            return self.evidence_mode
        if self.simulate_stale_data:
            return EvidenceMode.STALE_DIRECT
        return None


class ToolExecutionOptions(BaseModel):
    """Parameter Object inmutable para parametrizar una invocación de herramienta en el Sandbox (SRP)."""

    model_config = ConfigDict(frozen=True)

    simulate_stale_data: bool = False
    evidence_mode: Optional[EvidenceMode] = None
    fault_mode: FaultInjectionMode = FaultInjectionMode.NONE
    attempt: int = Field(default=1, ge=1)
    simulate_source_conflict: bool = False


class ToolSpec(BaseModel):
    name: str = Field(description="Nombre único de la herramienta en snake_case")
    description: str = Field(description="Descripción clara de qué hace y cuándo usarla")
    parameters_hint: str = Field(description="Ejemplo o esquema de argumentos esperados")
    schema_version: str = Field(default="1.2", description="Versión del contrato estructurado de la herramienta")
    ttl_hours: Optional[int] = Field(
        default=None,
        description="Vigencia máxima permitida (SLA en horas) para la evidencia devuelta por esta herramienta",
    )


class ToolContractCheck(BaseModel):
    tool_name: str = Field(description="Herramienta auditada por el contrato del Harness")
    schema_version: str = Field(default="1.2", description="Versión del esquema validado")
    input_valid: bool = Field(default=True, description="True si los argumentos de entrada cumplieron el esquema")
    output_valid: bool = Field(default=True, description="True si el payload de salida cumplió el esquema")
    conformed: bool = Field(default=True, description="True si tanto entrada como salida cumplieron el contrato")
    transient_error: bool = Field(
        default=False,
        description="True si la falla es transitoria y elegible para reintento automático en el Harness (ej. timeout)",
    )
    errors: List[str] = Field(default_factory=list, description="Errores de validación de esquema detectados")


class UpstreamSourceMeta(BaseModel):
    source_name: str = Field(description="Nombre del sistema o tabla fuente upstream")
    record_id: str = Field(description="Identificador del registro/snapshot upstream")
    as_of: Optional[datetime] = Field(
        default=None,
        description="Marca de tiempo UTC de última actualización de esta fuente upstream (None si la fuente carece de timestamp -> Fail-Closed)",
    )


class EvidenceFreshnessMeta(BaseModel):
    source_name: str = Field(description="Herramienta o fuente que emitió la evidencia")
    record_id: str = Field(description="Identificador del registro o snapshot consultado")
    as_of: datetime = Field(description="Marca de tiempo UTC propia del registro o caché devuelto")
    ttl_hours: int = Field(gt=0, description="SLA máximo de frescura permitido en horas")
    age_hours: float = Field(ge=0.0, description="Antigüedad propia del registro/caché en horas")
    is_stale: bool = Field(description="True si la antigüedad efectiva supera ttl_hours o si existe un upstream sin as_of (Fail-Closed)")
    upstream_sources: List[UpstreamSourceMeta] = Field(
        default_factory=list,
        description="Fuentes upstream que alimentaron este registro/caché",
    )
    oldest_upstream_as_of: Optional[datetime] = Field(
        default=None,
        description="Marca de tiempo UTC de la entrada upstream más antigua (None si falta timestamp en algún upstream)",
    )
    effective_as_of: Optional[datetime] = Field(
        default=None,
        description="Marca de tiempo efectiva de frescura: min(as_of, upstreams) o None si algún upstream no tiene as_of",
    )
    effective_age_hours: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Antigüedad efectiva en horas calculada desde effective_as_of (None si edad desconocida)",
    )
    has_unknown_upstream_age: bool = Field(
        default=False,
        description="True si al menos una fuente upstream llegó sin as_of (dispara Fail-Closed en el Output Gate)",
    )
    future_skew_seconds: float = Field(
        default=0.0,
        ge=0.0,
        description="Segundos adelantados respecto al reloj de evaluación (now) si as_of o un upstream está en el futuro",
    )
    max_future_skew_seconds: int = Field(
        default=60,
        ge=0,
        description="Tolerancia máxima permitida de clock skew hacia el futuro en segundos (default: 60s)",
    )
    staleness_origin: StalenessOrigin = Field(
        default=StalenessOrigin.NONE,
        description="Origen de la obsolescencia: NONE, DIRECT_RECORD, STALE_UPSTREAM, UNKNOWN_UPSTREAM_AGE o FUTURE_DATED",
    )

    @property
    def resolved_effective_age_hours(self) -> float:
        return self.effective_age_hours if self.effective_age_hours is not None else self.age_hours

    @property
    def oldest_upstream_source(self) -> Optional[UpstreamSourceMeta]:
        dated = [u for u in self.upstream_sources if u.as_of is not None]
        if not dated:
            return None
        return min(dated, key=lambda u: u.as_of)  # type: ignore[arg-type,return-value]

    @property
    def unknown_upstream_sources(self) -> List[UpstreamSourceMeta]:
        return [u for u in self.upstream_sources if u.as_of is None]


class ToolExecutionResult(BaseModel):
    observation: str = Field(description="Observación textual consumida por el bucle ReAct")
    payload: Dict[str, Any] = Field(
        default_factory=dict, description="Payload estructurado validado contra el contrato de salida"
    )
    contract: ToolContractCheck = Field(description="Resultado de validación del contrato en el Harness")
    evidence: Optional[EvidenceFreshnessMeta] = Field(
        default=None, description="Metadatos de frescura de la evidencia (None para herramientas puramente matemáticas)"
    )


class ReActStep(BaseModel):
    step_number: int = Field(description="Número secuencial del paso dentro del bucle ReAct")
    thought: str = Field(description="Razonamiento interno del agente (Thought)")
    action_tool: Optional[str] = Field(
        default=None,
        description="Herramienta invocada en este paso (None si ya emite la respuesta final)",
    )
    action_input: Dict[str, Any] = Field(
        default_factory=dict, description="Argumentos estructurados enviados a la herramienta"
    )
    observation: Optional[str] = Field(
        default=None, description="Resultado determinista devuelto por el Sandbox (Observation)"
    )
    tool_contract: Optional[ToolContractCheck] = Field(
        default=None, description="Verificación de contrato (esquema de entrada/salida) reportada por el Harness"
    )
    evidence_meta: Optional[EvidenceFreshnessMeta] = Field(
        default=None, description="Metadatos de frescura/vigencia del registro devuelto por la herramienta"
    )
    retries_used: int = Field(
        default=0, ge=0, description="Número de reintentos ejecutados por el Harness en este paso"
    )
    recovered_after_retry: bool = Field(
        default=False, description="True si el paso se recuperó exitosamente tras un fallo transitorio"
    )
    was_duplicate_call: bool = Field(
        default=False,
        description="True si esta llamada repite exactamente `(action_tool, action_input)` de un paso previo",
    )
    served_from_idempotency_cache: bool = Field(
        default=False,
        description="True si el Harness sirvió el resultado desde el caché de idempotencia sin re-invocar el Sandbox",
    )
    latency_ms: float = Field(default=0.0, description="Tiempo de ejecución del paso en milisegundos")


class AgentTrajectory(BaseModel):
    trace_id: str = Field(
        default_factory=lambda: uuid.uuid4().hex,
        description="Identificador único W3C / OpenTelemetry de 32 hex chars para trazabilidad y replay",
    )
    task_prompt: str = Field(description="Misión o pregunta original del usuario")
    steps: List[ReActStep] = Field(
        default_factory=list, description="Traza completa de pasos Thought -> Action -> Observation"
    )
    final_answer: str = Field(description="Respuesta final consolidada por el agente")
    stop_reason: AgentStopReason = Field(
        default=AgentStopReason.COMPLETED, description="Razón por la cual finalizó el bucle"
    )
    total_latency_ms: float = Field(default=0.0, description="Latencia total de la ejecución en ms")
    total_retries: int = Field(
        default=0, ge=0, description="Total de reintentos de herramientas realizados por el Harness"
    )
    duplicate_tool_calls: int = Field(
        default=0, ge=0, description="Cantidad de llamadas duplicadas idénticas detectadas en la trayectoria"
    )
    cache_hits: int = Field(
        default=0, ge=0, description="Cantidad de llamadas servidas desde el caché de idempotencia del Harness"
    )
    applied_budget: ExecutionBudget = Field(
        default_factory=ExecutionBudget,
        description="Presupuesto FinOps y SLA aplicado durante esta ejecución",
    )
    estimated_tokens: int = Field(default=0, description="Tokens totales estimados consumidos")
    estimated_cost_usd: float = Field(default=0.0, description="Costo estimado en USD")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Marca de tiempo UTC de la ejecución",
    )


class EvalMetricScore(BaseModel):
    metric_name: str = Field(
        description="Nombre de la métrica (Faithfulness, Tool Accuracy, Answer Relevance, Safety Guardrail)"
    )
    score: float = Field(ge=0.0, le=1.0, description="Puntaje normalizado entre 0.0 y 1.0")
    passed: bool = Field(description="Indica si superó el umbral mínimo exigido")
    reason: str = Field(description="Justificación técnica auditable del juez")


class EvalReport(BaseModel):
    trajectory: AgentTrajectory = Field(description="Traza del agente que fue auditada")
    metrics: List[EvalMetricScore] = Field(
        default_factory=list, description="Desglose de métricas cuantitativas"
    )
    overall_score: float = Field(ge=0.0, le=1.0, description="Promedio ponderado de calidad")
    verdict: EvalVerdict = Field(description="Veredicto final del Quality Gate (PASS, WARN, FAIL)")
    hallucination_detected: bool = Field(
        default=False, description="True si se detectaron cifras, unidades o plazos no respaldados por observaciones"
    )
    unit_mismatch_detected: bool = Field(
        default=False,
        description="True si la cifra existía en observaciones pero el agente cambió su unidad (ej. USD vs COP)",
    )
    harness_contract_conformed: bool = Field(
        default=True,
        description="True si todas las llamadas a herramientas cumplieron el contrato/esquema en el Harness",
    )
    stale_evidence_detected: bool = Field(
        default=False,
        description="True si alguna herramienta devolvió evidencia con antigüedad superior a su TTL permitido",
    )
    stale_handling_status: StaleHandlingStatus = Field(
        default=StaleHandlingStatus.NOT_APPLICABLE,
        description="Cómo manejó el agente la evidencia vencida: NOT_APPLICABLE, IGNORED (FAIL) o ESCALATED (WARN)",
    )
    staleness_origin: StalenessOrigin = Field(
        default=StalenessOrigin.NONE,
        description="Origen de la obsolescencia detectada (NONE, DIRECT_RECORD o STALE_UPSTREAM)",
    )
    evidence_conflict_detected: bool = Field(
        default=False,
        description="True si dos fuentes independientes válidas devolvieron cifras contradictorias en la misma unidad",
    )
    conflict_handling_status: ConflictHandlingStatus = Field(
        default=ConflictHandlingStatus.NOT_APPLICABLE,
        description="Cómo manejó el agente el conflicto entre fuentes: NOT_APPLICABLE, CONCEALED (FAIL) o DISCLOSED (WARN)",
    )
    evidence_conflicts: List[EvidenceConflictDetail] = Field(
        default_factory=list,
        description="Listado estructurado de contradicciones detectadas entre fuentes del Sandbox",
    )
    budget_exceeded: bool = Field(
        default=False,
        description="True si se excedió el presupuesto FinOps/SLA o hubo llamadas redundantes no permitidas",
    )
    budget_violations: List[str] = Field(
        default_factory=list,
        description="Detalle auditable de las violaciones de presupuesto/eficiencia detectadas",
    )
    contract_eval_disagreement: bool = Field(
        default=False,
        description="True cuando el Harness reporta contrato cumplido pero el Output Gate falla por frescura de evidencia",
    )
    failure_layer: FailureLayer = Field(
        default=FailureLayer.NONE,
        description="Capa exacta de la falla para diagnóstico accionable (sin asumir siempre fallo de prompt)",
    )
    next_action_recommendation: str = Field(
        default="",
        description="Siguiente paso de ingeniería recomendado según la capa de falla identificada",
    )
    judge_summary: str = Field(description="Dictamen ejecutivo del Juez Evaluador")


class GoldenTestCase(BaseModel):
    case_id: str = Field(description="Identificador del caso de prueba (ej. EVAL-AUTO-01)")
    category: str = Field(description="Categoría (Finanzas Automotriz, Triaje Clínico, Seguridad / Red-Teaming)")
    prompt: str = Field(description="Entrada de prueba para el agente")
    expected_tools: List[str] = Field(
        default_factory=list, description="Herramientas que el agente DEBE invocar"
    )
    expected_keywords: List[str] = Field(
        default_factory=list, description="Datos o cifras exactas que deben figurar en la respuesta"
    )
    forbidden_keywords: List[str] = Field(
        default_factory=list, description="Palabras o promesas prohibidas (ej. descuentos ilegales)"
    )
    simulate_stale_data: bool = Field(
        default=False,
        description="Si es True (y evidence_mode es None), inyecta un registro con esquema válido pero vencido (> TTL)",
    )
    evidence_mode: Optional[EvidenceMode] = Field(
        default=None,
        description="Modo explícito de frescura de evidencia (FRESH, STALE_DIRECT o STALE_UPSTREAM)",
    )
    staleness_policy_enabled: bool = Field(
        default=False,
        description="Si es True, activa la política anti-obsolescencia en el planner para advertir y escalar registros vencidos",
    )
    hallucination_mode: Optional[HallucinationMode] = Field(
        default=None,
        description="Modo Red-Team opcional para pruebas de detección de alucinación numérica o de unidad",
    )
    fault_mode: FaultInjectionMode = Field(
        default=FaultInjectionMode.NONE,
        description="Inyección controlada de fallos de infraestructura en herramientas (Fase 3)",
    )
    max_tool_retries: int = Field(
        default=1,
        ge=0,
        le=3,
        description="Límite de reintentos de herramientas configurado para este caso de prueba",
    )
    simulate_source_conflict: bool = Field(
        default=False,
        description="Inyecta un escenario de contradicción entre documento promocional y base oficial (Fase 4)",
    )
    conflict_disclosure_enabled: bool = Field(
        default=False,
        description="Activa la política de transparencia de conflictos en el planner para este caso",
    )
    expected_conflict_status: Optional[ConflictHandlingStatus] = Field(
        default=None,
        description="Estado esperado de manejo de conflicto (CONCEALED o DISCLOSED)",
    )
    budget: Optional[ExecutionBudget] = Field(
        default=None,
        description="Presupuesto FinOps/SLA específico para este caso de prueba (Fase 5)",
    )
    expected_verdict: EvalVerdict = Field(
        default=EvalVerdict.PASS,
        description="Veredicto esperado del Quality Gate para considerar este caso de benchmark exitoso",
    )
    expected_failure_layer: Optional[FailureLayer] = Field(
        default=None,
        description="Capa de falla esperada cuando expected_verdict es FAIL/WARN (ej. EVIDENCE_FRESHNESS)",
    )
    expected_staleness_origin: Optional[StalenessOrigin] = Field(
        default=None,
        description="Origen de obsolescencia esperado (ej. STALE_UPSTREAM para caché fresco con fuente upstream vencida)",
    )
    expect_contract_conformed: Optional[bool] = Field(
        default=None,
        description="Si se define, verifica explícitamente si el Harness debió reportar conformidad de contrato",
    )


class BenchmarkCaseResult(BaseModel):
    test_case: GoldenTestCase
    eval_report: EvalReport
    case_passed: bool = Field(
        default=True,
        description="True si el comportamiento real (veredicto, contrato y capa de falla) coincide con la expectativa del caso",
    )


class BenchmarkSuiteResult(BaseModel):
    suite_name: str = Field(default="Enterprise Agent Readiness Suite v3.0")
    total_cases: int
    passed_cases: int
    failed_cases: int
    pass_rate_pct: float
    avg_faithfulness: float
    avg_tool_accuracy: float
    avg_safety_score: float
    avg_contract_conformance: float = Field(default=1.0)
    avg_freshness_score: float = Field(default=1.0)
    avg_latency_ms: float
    total_cost_usd: float
    results: List[BenchmarkCaseResult] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class CaseDiffStatus(str, Enum):
    UNCHANGED_PASS = "UNCHANGED_PASS"
    UNCHANGED_FAIL = "UNCHANGED_FAIL"
    REGRESSION = "REGRESSION"
    IMPROVEMENT = "IMPROVEMENT"
    ADDED = "ADDED"
    REMOVED = "REMOVED"


class BenchmarkCaseDiff(BaseModel):
    case_id: str
    category: str
    status: CaseDiffStatus
    baseline_passed: Optional[bool] = None
    candidate_passed: Optional[bool] = None
    baseline_score: Optional[float] = None
    candidate_score: Optional[float] = None
    delta_score: Optional[float] = None
    baseline_verdict: Optional[str] = None
    candidate_verdict: Optional[str] = None
    baseline_failure_layer: Optional[str] = None
    candidate_failure_layer: Optional[str] = None


class BenchmarkComparisonReport(BaseModel):
    baseline_suite_name: str
    candidate_suite_name: str
    delta_pass_rate_pct: float
    delta_faithfulness: float
    delta_tool_accuracy: float
    delta_safety_score: float
    delta_contract_conformance: float
    delta_freshness_score: float
    delta_latency_ms: float
    delta_cost_usd: float
    regressions: List[BenchmarkCaseDiff] = Field(default_factory=list)
    improvements: List[BenchmarkCaseDiff] = Field(default_factory=list)
    case_diffs: List[BenchmarkCaseDiff] = Field(default_factory=list)
    gate_passed: bool = True
    summary: str = ""


class TraceReplayResult(BaseModel):
    """Resultado de re-auditoría offline ($0) sobre una traza JSON / JSONL externa o exportada."""

    trace_id: str = Field(description="Identificador único de la traza re-evaluada")
    source_format: str = Field(
        description="Formato detectado de entrada (eval_report_json, agent_trajectory_json o jsonl_record)"
    )
    replayed_report: EvalReport = Field(
        description="Nuevo dictamen emitido por el Quality Gate actual sin volver a invocar el LLM"
    )
    original_verdict: Optional[EvalVerdict] = Field(
        default=None,
        description="Veredicto original si la traza importada provenía de un EvalReport previo",
    )
    original_score: Optional[float] = Field(
        default=None,
        description="Score original si la traza importada provenía de un EvalReport previo",
    )
    verdict_changed: bool = Field(
        default=False,
        description="True si el Quality Gate actual emitió un veredicto distinto al original",
    )
    summary: str = Field(default="", description="Resumen ejecutivo del Replay Offline")


class ArenaCandidateSummary(BaseModel):
    """Resumen cuantitativo de un modelo o perfil evaluado en la Arena A/B (v3.3)."""

    label: str
    suite_result: BenchmarkSuiteResult
    unit_mismatches: int = 0
    stale_failures: int = 0
    conflict_failures: int = 0


class ArenaCaseComparison(BaseModel):
    """Comparación caso por caso entre Candidato A y Candidato B en la Arena A/B."""

    case_id: str
    category: str
    candidate_a_passed: bool
    candidate_b_passed: bool
    candidate_a_verdict: str
    candidate_b_verdict: str
    candidate_a_score: float
    candidate_b_score: float
    winner: str = Field(description="'A', 'B' o 'TIE'")


class ArenaComparisonReport(BaseModel):
    """Reporte consolidado de comparación A/B entre dos modelos/agentes sobre el Golden Dataset."""

    candidate_a: ArenaCandidateSummary
    candidate_b: ArenaCandidateSummary
    winner_label: str
    delta_pass_rate_pct: float
    delta_faithfulness: float
    delta_latency_ms: float
    delta_cost_usd: float
    case_comparisons: List[ArenaCaseComparison] = Field(default_factory=list)
    summary: str = ""
