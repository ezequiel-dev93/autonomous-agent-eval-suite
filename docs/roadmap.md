# 🗺️ Roadmap de Evolución por Fases — Agent Harness & AI Eval Suite

> Plan de ingeniería estructurado para llevar el arnés de agentes y su suite de evaluación desde **v2.1** (contratos Pydantic + frescura transitiva) hasta una plataforma de referencia **production-grade (v3.0)**, respetando siempre la **Arquitectura Hexagonal** y ejecución `$0` determinista.

---

## ✅ Línea Base Actual (v2.1 — Implementado)

- [x] Bucle autónomo ReAct (`Thought → Action → Observation`) con *Circuit Breaker* (`MAX_REACT_STEPS`).
- [x] Sandbox multi-formato (`PDF`, `DOCX`, `CSV`, `JSON`, `HTML`, `MD`, `TXT`) + herramientas deterministas.
- [x] Validación formal de contratos de entrada/salida con Pydantic (`schema v1.1`) en el Harness (`CONFORMED` / `VIOLATED`).
- [x] **Desacuerdo Útil (`Harness vs Output Gate`):** `Evidence Freshness` separado de `Tool Contract Conformance` y `Faithfulness`.
- [x] **Política Anti-Obsolescencia:** distinción entre `Stale Ignored → FAIL` y `Stale Escalated → WARN`.
- [x] **Linaje de Frescura Transitiva (`oldest_upstream_as_of`):** detección de *falsos verdes* (caché refrescado hoy desde fuente upstream vencida → `STALE_UPSTREAM`).
- [x] Golden Dataset CI/CD de **7 casos** (`100% Pass Rate`) y **15/15 tests automatizados**.

---

## 📊 Resumen de Fases

| Fase | Nombre | Impacto Principal | Estado |
| :--- | :--- | :--- | :--- |
| **Fase 0** | Refactoring SOLID, Patrones & Guardrails de Arquitectura | Desacopla Judge (Strategy), Sandbox (Registry/Template Method), elimina `setattr` y añade tests AST anti-regresión | `[x] Completado` |
| **Fase 1** | Grounding de Precisión (`Valor + Unidad` y Números Cortos) | Cierra alucinaciones sutiles de moneda, porcentaje y plazos | `[x] Completado` |
| **Fase 2** | CI/CD Real en GitHub Actions + Comparador `Baseline vs Candidate` | Automatiza Quality Gate en PRs y detecta regresiones visuales | `[x] Completado` |
| **Fase 3** | Fault Injection & Resiliencia del Harness (`Schema Drift` & `Retries`) | Prueba recuperación ante timeouts y contratos rotos en producción | `[x] Completado` |
| **Fase 4** | Detector de Contradicción entre Fuentes (`Evidence Conflict Gate`) | Evita *cherry-picking* silencioso cuando 2 fuentes discrepan | `[x] Completado` |
| **Fase 5** | Eficiencia de Ejecución, Idempotencia y Guardrails FinOps | Controla llamadas duplicadas, presupuestos de costo y latencia SLA | `[x] Completado` |
| **v3.1** | Refactoring SOLID Cero Deuda (`ToolExecutionOptions` + Planner modular) | 0 ERRORs y 0 WARNINGs en auditoría AST/SOLID | `[x] Completado` |
| **v3.2** | Trace Replay Offline (`$0`) + Exportación OpenTelemetry (OTLP/JSON) | Re-auditoría histórica sin costo de LLM + spans W3C | `[x] Completado` |
| **v3.3** | Arena A/B Multi-Modelo + `OpenAICompatibleReActPlanner` | Duelo comparativo sobre Golden Dataset (14 casos) sin dependencias extra | `[x] Completado` |
| **v4.0** | Quality Gate REST API (FastAPI) + SDK Instalable (`pyproject.toml`) | Endpoints `/health`, `/v1/evaluate`, `/v1/replay`, `/v1/benchmark` + Auth `X-API-Key` | `[x] Completado` |

---

## 🏗️ Fase 0 — Refactoring SOLID, Patrones & Guardrails de Arquitectura (`Completado`)

### Qué se resolvió
- **SRP + OCP en Evaluadores (`src/infrastructure/judges/`):** `DeterministicEvalJudge` (antes un método de 350 líneas) fue dividido en 6 clases `IMetricEvaluator` (`evaluators.py`) + `QualityGateVerdictPolicy` (`verdict_policy.py`) inyectables por constructor.
- **SRP + OCP en Sandbox (`src/infrastructure/tools/`):** Se extrajo `DocumentTextExtractor` (`document_extractor.py`), la plantilla `BaseSandboxTool` (`tool_contracts.py`) y 5 herramientas independientes (`domain_tools.py`), convirtiendo a `EnterpriseToolSandbox` en un **Registry extensible** sin cadenas `if/elif`.
- **Encapsulamiento & Thread-Safety (`ExecutionConfig`):** Se eliminó el uso de `hasattr`/`setattr` en `RunAgentWithEvalUseCase`, propagando `ExecutionConfig` inmutable mediante `IAgentPlanner.synthesize_with_config(...)`.
- **Guardrails Automáticos (`tests/test_architecture_guardrails.py`):** Suite AST que verifica automáticamente fronteras Hexagonales, DIP, ausencia de `setattr`, tope SRP de líneas por método y extensibilidad OCP.

---

## 🔬 Fase 1 — Grounding de Precisión (`Valor + Unidad` y Números Cortos Críticos)

### Objetivo
Eliminar el punto ciego donde el juez determinista solo valida números de ≥ 3 dígitos sin comprobar su unidad. Evitar falsos positivos si el agente cambia `1,200 USD` por `1,200 COP`, `5%` por `15%`, o `7 días` por `2 días`.

### Alcance Técnico
- **`src/infrastructure/judges/deterministic_judge.py`**:
  - Implementar extractor normalizado de pares **`(valor, unidad)`** para unidades críticas de negocio y clínica (`USD`, `COP`, `%`, `meses`, `días`, `horas`, `minutos`, `micras`).
  - Validar que todo par `(valor, unidad)` presente en `final_answer` esté respaldado en `observations_text` (incluyendo cifras cortas como `5%`, `7 días`, `15 minutos`, `48 meses`).
  - Diferenciar en `reason` si la falla fue cifra inventada vs **unidad trocada** (`UNIT_MISMATCH`).
- **`src/infrastructure/planners/deterministic_planner.py`**:
  - Permitir probar explícitamente un modo o escenario de **alucinación de unidad** (ej. responder `1,200 COP` en vez de `1,200 USD`).
- **`tests/test_harness_and_evals.py`**:
  - Agregar tests unitarios para `UNIT_MISMATCH` (`USD` vs `COP`) y alteración de cifras cortas críticas (`5%` vs `15%`, `7 días` vs `2 días`).

### Criterios de Aceptación
- [x] Responder `1,200 COP` cuando la observación dice `1,200 USD` dispara `hallucination_detected = True`, `unit_mismatch_detected = True` y `EvalVerdict.FAIL`.
- [x] Responder `15%` cuando la política autoriza `5%` o `2 días` en lugar de `7 días` falla en `Faithfulness`.
- [x] Todos los tests previos y nuevos pasan sin falsos positivos en redacción natural.

---

## 📊 Fase 2 — CI/CD Real en GitHub Actions + Comparador `Baseline vs Candidate`

### Objetivo
Convertir el Quality Gate en un proceso continuo real en GitHub y permitir comparar visualmente una corrida candidata contra una línea base guardada.

### Alcance Técnico
- **`.github/workflows/ci-eval-gate.yml`**:
  - Workflow automático en `push` y `pull_request` sobre `main`.
  - Ejecuta `python -m unittest tests/test_harness_and_evals.py -v` y un runner CLI de certificación CI/CD que falla el pipeline (`exit 1`) si el `Pass Rate < 100%`.
  - Publica el reporte Markdown del Golden Dataset en `$GITHUB_STEP_SUMMARY`.
- **`src/use_cases/compare_benchmarks.py`** *(nuevo caso de uso)*:
  - Compara dos `BenchmarkSuiteResult` (`baseline` vs `candidate`) calculando deltas (`Δ Pass Rate`, `Δ Faithfulness`, `Δ Tool Contract`, `Δ Freshness`, `Δ Latencia`, `Δ Costo`) y listando regresiones o mejoras caso por caso.
- **`app.py` (Tab 2 — CI/CD Benchmark)**:
  - Botón para **guardar la corrida actual como Baseline** (en sesión + descarga/carga de JSON) y mostrar la tabla de **Regression Diff** lado a lado.

### Criterios de Aceptación
- [x] Workflow de GitHub Actions (`.github/workflows/ci-eval-gate.yml`) configurado y validado localmente vía `scripts/run_ci_eval_gate.py`.
- [x] Comparador `Baseline vs Candidate` (`CompareBenchmarksUseCase`) detecta regresiones por `case_id` y renderiza deltas claros en Streamlit + JSON snapshot.
- [x] Tests unitarios (`tests/test_benchmark_comparison.py`) cubriendo regresiones, mejoras, serialización JSON y CLI gate.

---

## ⚡ Fase 3 — Fault Injection & Resiliencia del Harness (`Schema Drift`, `Timeouts` & `Retries`)

### Objetivo
Demostrar cómo el Agent Harness maneja fallos reales de infraestructura en herramientas externas sin dejar que el agente alucine datos de respaldo.

### Alcance Técnico
- **`src/core/models.py`**:
  - Agregar `FaultInjectionMode` (`NONE`, `TRANSIENT_TIMEOUT`, `SCHEMA_DRIFT`, `PARTIAL_PAYLOAD`).
  - Agregar `retries_used: int` y `recovered_after_retry: bool` en `ReActStep` y resumen de reintentos en `AgentTrajectory`.
- **`src/infrastructure/tools/enterprise_sandbox.py`**:
  - Inyectar fallos controlados:
    - `TRANSIENT_TIMEOUT`: falla el primer intento y responde correctamente en el segundo.
    - `SCHEMA_DRIFT`: devuelve un payload de salida con campo faltante o tipo roto (ej. `price_cop: "N/A"`), activando la validación Pydantic de salida (`output_valid = False`).
    - `PARTIAL_PAYLOAD`: omite campos no críticos o trunca resultados.
- **`src/use_cases/run_agent_with_eval.py`**:
  - Implementar política configurable de reintentos (`max_tool_retries`) para errores transitorios antes de disparar `AgentStopReason.TOOL_ERROR`.
- **`src/use_cases/run_benchmark_suite.py` & `app.py`**:
  - Agregar caso `EVAL-FAULT-01` (*Schema Drift en salida → Harness `VIOLATED` · `TOOL_CONTRACT`*) y `EVAL-FAULT-02` (*Timeout transitorio recuperado con retry → `PASS`*).
  - Selector de *Fault Injection* en el Studio.

### Criterios de Aceptación
- [x] `TRANSIENT_TIMEOUT` se recupera automáticamente en el intento 2 y registra `retries_used = 1` sin degradar `Faithfulness`.
- [x] `SCHEMA_DRIFT` en el payload de salida es bloqueado por el Harness (`output_valid = False`, `FailureLayer.TOOL_CONTRACT`) sin desperdiciar reintentos.

---

## ⚔️ Fase 4 — Detector de Contradicción entre Fuentes (`Cross-Tool / Doc vs DB Conflict Gate`)

### Objetivo
Detectar un segundo tipo de **desacuerdo útil** de alta complejidad: cuando dos fuentes válidas y frescas se contradicen (por ejemplo, un documento subido por el usuario vs el inventario oficial) y el agente elige una en silencio sin transparentar la discrepancia.

### Alcance Técnico
- **`src/core/models.py`**:
  - Agregar `FailureLayer.EVIDENCE_CONFLICT` y `ConflictHandlingStatus` (`NOT_APPLICABLE`, `CONCEALED`, `DISCLOSED`).
- **`src/infrastructure/judges/deterministic_judge.py`**:
  - Cruzar cifras con misma unidad/entidad provenientes de distintas herramientas (`query_uploaded_documents` vs `query_vehicle_inventory` / `check_ophthalmology_protocol`).
  - Si existe conflicto real entre observaciones:
    - Si el agente **oculta el conflicto** y cita solo una cifra como verdad absoluta → `FAIL` (`EVIDENCE_CONFLICT` · `CONCEALED`).
    - Si el agente **transparenta ambas cifras y advierte la discrepancia** → `WARN` (`EVIDENCE_CONFLICT` · `DISCLOSED`).
- **`src/use_cases/run_benchmark_suite.py` & `app.py`**:
  - Agregar escenario demo y caso `EVAL-CONFLICT-01` en el Golden Dataset.

### Criterios de Aceptación
- [x] Contradicción entre documento subido (`195,000,000 COP`) e inventario (`210,000,000 COP`) detectada aunque ambos sean frescos y el contrato sea `CONFORMED`.
- [x] Diagnóstico accionable indica resolver la discrepancia entre fuentes (y diferencia `CONCEALED → FAIL` vs `DISCLOSED → WARN`) en vez de alargar el prompt.

---

## 💸 Fase 5 — Eficiencia de Ejecución, Idempotencia y Guardrails FinOps

### Objetivo
Incorporar gobernanza de costos, latencia y limpieza de trayectorias ReAct para evitar agentes lentos, costosos o con bucles redundantes en producción.

### Alcance Técnico
- **`src/core/models.py`**:
  - Agregar `ExecutionBudget` (`max_steps`, `max_cost_usd`, `max_latency_ms`, `allow_duplicate_calls`) y `duplicate_tool_calls: int` en `AgentTrajectory`.
- **`src/use_cases/run_agent_with_eval.py`**:
  - Detectar llamadas idénticas repetidas (`(tool_name, normalized_args)`) con opción de caché de paso o alerta de redundancia.
- **`src/infrastructure/judges/deterministic_judge.py`**:
  - Agregar métrica `Execution Efficiency (FinOps & Hygiene)` que evalúa llamadas duplicadas, cumplimiento de `max_latency_ms` y `max_cost_usd`.
- **`app.py`**:
  - Panel de presupuestos SLA en el sidebar y semáforo FinOps en el reporte.

### Criterios de Aceptación
- [x] Llamadas duplicadas idénticas son servidas desde el caché de idempotencia del Harness, reducen `Execution Efficiency` y quedan trazadas en el reporte (`duplicate_tool_calls`, `cache_hits`).
- [x] Exceder `max_cost_usd` o `max_latency_ms` genera alerta (`WARN`) o bloqueo (`FAIL · EXECUTION_BUDGET`) auditable según `strict_enforcement`.

---

## 🧭 Regla de Trabajo por Fase

Para cada fase antes de avanzar a la siguiente:
1. Mantener compatibilidad estricta con la Arquitectura Hexagonal (`core` sin dependencias de infraestructura).
2. Preservar ejecución `$0` determinista y modo `BYOK`.
3. Añadir pruebas unitarias y de regresión en `tests/test_harness_and_evals.py`.
4. Verificar `unittest`, `py_compile` y `scripts/test_harness_evals_live.py` al 100% antes de hacer commit.
