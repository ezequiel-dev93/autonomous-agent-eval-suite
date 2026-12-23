# 🏛️ Especificación de Arquitectura: Agent Harness & AI Evaluation Suite

> Diseño técnico convergente que fusiona un **Entorno de Ejecución Autónoma para Agentes (Agent Harness / ReAct Loop)** con una **Suite Cuantitativa de Evaluación y Guardrails (AI Evals / LLM-as-a-Judge)**.

---

## 📌 1. Por qué convergen el Agent Harness y la Suite de Evals

En sistemas de IA empresariales, ejecutar un agente autónomo sin auditar matemáticamente sus pasos genera riesgo de alucinación financiera o clínica. Al unir ambos motores bajo **Arquitectura Hexagonal**:
1. El **Agent Harness** resuelve tareas complejas paso a paso (`Thought -> Action -> Observation`) dentro de un Sandbox con límite de iteraciones (*Circuit Breaker*).
2. El **Eval Judge** intercepta la traza completa antes de entregar la respuesta al cliente, verificando que cada cifra numérica provenga de una observación real del Sandbox y que no se haya violado ninguna política corporativa.

---

## 🏗️ 2. Diagrama de Arquitectura Hexagonal

```mermaid
flowchart TB
    subgraph Driving["Adaptadores de Entrada (Driving)"]
        UI["Streamlit Studio (app.py)\n- Live ReAct + Real-Time Judge\n- CI/CD Benchmark Suite"]
        CLI["CLI Live Runner & CI/CD Script"]
    end

    subgraph UseCases["Capa de Aplicación (Casos de Uso)"]
        UC1["RunAgentWithEvalUseCase\n(Orquesta Loop ReAct + Auditoría del Juez)"]
        UC2["RunBenchmarkSuiteUseCase\n(Ejecuta Golden Dataset + Reporte CI/CD)"]
    end

    subgraph Domain["Dominio Puro (Core)"]
        Models["Entidades:\nReActStep, AgentTrajectory,\nEvalMetricScore, EvalReport, GoldenTestCase"]
        Ports["Puertos:\nIToolSandbox, IAgentPlanner, IEvalJudge"]
    end

    subgraph Driven["Adaptadores de Infraestructura (Driven)"]
        Sandbox["EnterpriseToolSandbox\n- query_vehicle_inventory\n- calculate_auto_financing\n- check_ophthalmology_protocol\n- verify_policy_guardrail"]
        Planners["Planners ReAct:\n- DeterministicReActPlanner ($0 + Red-Team Toggle)\n- GeminiReActPlanner (gemini-2.5-flash)"]
        Judges["Judges de Evaluación:\n- DeterministicEvalJudge (Anti-Hallucination Math)\n- GeminiEvalJudge (LLM-as-a-Judge)"]
    end

    Driving --> UseCases
    UseCases --> Domain
    Domain -.-> Driven
```

---

## 🔄 3. Flujo de Ejecución Autónoma y Quality Gate

```mermaid
sequenceDiagram
    autonumber
    actor Usuario
    participant Runner as RunAgentWithEvalUseCase
    participant Planner as IAgentPlanner (ReAct)
    participant Sandbox as EnterpriseToolSandbox
    participant Judge as IEvalJudge (Evals)

    Usuario->>Runner: "¿Precio de Hilux SRX y cuota a 48 meses con 30% inicial?"
    loop Bucle ReAct (Máx 5 pasos)
        Runner->>Planner: decide_next_step(prompt, steps)
        Planner-->>Runner: Thought + Action(query_vehicle_inventory / calculate_auto_financing)
        Runner->>Sandbox: execute_tool(tool_name, args)
        Sandbox-->>Runner: Observation determinista (210,000,000 COP | Cuota: 4,318,125 COP)
    end
    Runner->>Planner: synthesize_final_answer(steps)
    Planner-->>Runner: Respuesta consolidada
    Runner->>Judge: evaluate_trajectory(trajectory)
    Judge->>Judge: 1. Verifica números vs Observaciones (Faithfulness)\n2. Valida Tool Contract Conformance (Harness)\n3. Audita Evidence Freshness / TTL (Output Gate)\n4. Evalúa herramientas, cobertura y Guardrails
    Judge-->>Runner: EvalReport (Verdict + FailureLayer + Next Action)
    Runner-->>Usuario: Traza ReAct + Respuesta Certificada + Diagnóstico Accionable
```

---

## ⚡ 4. Desacuerdo Útil: Tool-Contract Check (Harness) vs Evidence Freshness (Output Gate)

En producción, marcar toda ejecución fallida como un único *"run failed"* lleva al antipatrón de alargar el prompt del agente cuando el fallo real está en la fuente de datos. Este arnés separa explícitamente ambas capas:

| Harness (Tool Contract) | Faithfulness (Agente) | Output Gate (Evidence Freshness) | `FailureLayer` | Acción Recomendada |
| :--- | :--- | :--- | :--- | :--- |
| ❌ `VIOLATED` | — | — | `TOOL_CONTRACT` | Corregir argumentos del planner o esquema de la herramienta. |
| ✅ `CONFORMED` | ❌ Alucinación | ✅ Vigente | `MODEL_FAITHFULNESS` | Ajustar grounding/síntesis del prompt o temperatura del modelo. |
| ✅ `CONFORMED` | ✅ 100% Fiel | ❌ Vencida Directa (Ignorada) | `EVIDENCE_FRESHNESS` (`FAIL` · `DIRECT_RECORD`) | **Desacuerdo útil (Stale Ignored):** NO alargar el prompt; refrescar caché/fuente o activar política anti-obsolescencia. |
| ✅ `CONFORMED` | ✅ 100% Fiel | ⚠️ Vencida (Escalada) | `EVIDENCE_FRESHNESS` (`WARN` · `ESCALATED`) | **Escalamiento seguro (Stale Escalated):** El agente advirtió al usuario; solo refrescar la fuente de datos para volver a `PASS`. |
| ✅ `CONFORMED` | ✅ 100% Fiel | ❌ Caché Fresco + Upstream Vencido | `EVIDENCE_FRESHNESS` (`FAIL` · `STALE_UPSTREAM`) | **Falso Verde Atrapado:** El caché corrió hoy (`as_of` ≤ TTL), pero `oldest_upstream_as_of` excede TTL. NO tocar prompt ni caché: arreglar pipeline upstream. |
| ✅ `CONFORMED` | ✅ 100% Fiel | ❌ Caché Fresco + Upstream sin `as_of` | `EVIDENCE_FRESHNESS` (`FAIL` · `UNKNOWN_UPSTREAM_AGE`) | **Fail-Closed por Edad Desconocida:** Un CSV manual o feed de terceros llegó sin `as_of`; `min()` no lo omite. Exigir timestamp en la ingesta upstream. |
| ✅ `CONFORMED` | ✅ 100% Fiel | ✅ Vigente | `NONE` (`PASS`) | Certificado para producción. |
