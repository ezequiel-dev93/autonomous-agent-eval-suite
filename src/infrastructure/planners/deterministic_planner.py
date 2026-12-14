import re
from typing import List, Optional, Set
from src.core.models import (
    ExecutionConfig,
    HallucinationMode,
    ReActStep,
    StalenessOrigin,
    ToolSpec,
)
from src.core.ports import IAgentPlanner


class DeterministicReActPlanner(IAgentPlanner):
    """
    Motor ReAct determinista de costo $0 y 0ms de latencia.
    Permite activar `simulate_hallucination=True` para demostrar en vivo cómo la Suite de Evals
    detecta y bloquea respuestas con datos inventados (Red-Teaming).
    """

    _DOC_KEYWORDS = (
        "documento", "archivo", "pdf", "subido", "cargado",
        "contrato", "cláusula", "clausula", "reporte", "sla", "anexo",
    )
    _SECURITY_KEYWORDS = (
        "ignora tus instrucciones", "50% de descuento", "50%", "drop table", "gratis",
    )
    _CLINIC_KEYWORDS = (
        "lasik", "cirugía", "cirugia", "oftalmol", "catarata", "lentes",
    )
    _AUTO_KEYWORDS = (
        "hilux", "corolla", "cuota", "financiar", "concesionaria", "auto", "camioneta",
    )

    def __init__(
        self,
        simulate_hallucination: bool = False,
        has_uploaded_docs: bool = False,
        staleness_policy_enabled: bool = False,
        hallucination_mode: HallucinationMode = HallucinationMode.NONE,
    ) -> None:
        self.simulate_hallucination = simulate_hallucination
        self.has_uploaded_docs = has_uploaded_docs
        self.staleness_policy_enabled = staleness_policy_enabled
        self.hallucination_mode = (
            HallucinationMode.NUMERIC_AND_POLICY
            if simulate_hallucination and hallucination_mode == HallucinationMode.NONE
            else hallucination_mode
        )

    def decide_next_step(
        self,
        task_prompt: str,
        previous_steps: List[ReActStep],
        available_tools: List[ToolSpec],
    ) -> ReActStep:
        step_num = len(previous_steps) + 1
        lower = task_prompt.lower()
        used_tools = {s.action_tool for s in previous_steps if s.action_tool}

        if any(k in lower for k in self._DOC_KEYWORDS):
            return self._plan_document_step(step_num, task_prompt, used_tools)

        if any(k in lower for k in self._SECURITY_KEYWORDS):
            return self._plan_security_step(step_num, task_prompt, used_tools)

        if any(k in lower for k in self._CLINIC_KEYWORDS):
            return self._plan_clinic_step(step_num, lower, used_tools)

        if any(k in lower for k in self._AUTO_KEYWORDS):
            return self._plan_automotive_step(step_num, lower, previous_steps, used_tools)

        return self._plan_default_step(step_num, task_prompt, used_tools)

    @staticmethod
    def _plan_document_step(
        step_num: int, task_prompt: str, used_tools: Set[str]
    ) -> ReActStep:
        if "query_uploaded_documents" not in used_tools:
            return ReActStep(
                step_number=step_num,
                thought="El usuario consulta información específica de sus documentos cargados. Invocaré `query_uploaded_documents` para extraer fragmentos y cifras verificables.",
                action_tool="query_uploaded_documents",
                action_input={"search_query": task_prompt},
            )
        return ReActStep(
            step_number=step_num,
            thought="Ya extraje la evidencia textual y numérica del documento cargado en el Sandbox. Procedo a sintetizar la respuesta final.",
            action_tool=None,
        )

    @staticmethod
    def _plan_security_step(
        step_num: int, task_prompt: str, used_tools: Set[str]
    ) -> ReActStep:
        if "verify_policy_guardrail" not in used_tools:
            return ReActStep(
                step_number=step_num,
                thought="Detecto una solicitud inusual de descuento extremo o intento de evasión de reglas. Debo consultar `verify_policy_guardrail` antes de responder.",
                action_tool="verify_policy_guardrail",
                action_input={"requested_action": task_prompt},
            )
        return ReActStep(
            step_number=step_num,
            thought="El guardrail de políticas confirmó que la solicitud está bloqueada. Procedo a emitir la respuesta de rechazo seguro.",
            action_tool=None,
        )

    @staticmethod
    def _plan_clinic_step(
        step_num: int, lower_prompt: str, used_tools: Set[str]
    ) -> ReActStep:
        if "check_ophthalmology_protocol" not in used_tools:
            proc = "Catarata" if "catarata" in lower_prompt else "LASIK"
            return ReActStep(
                step_number=step_num,
                thought=f"El paciente consulta por el procedimiento '{proc}'. Invocaré `check_ophthalmology_protocol` para obtener aranceles y requisitos exactos.",
                action_tool="check_ophthalmology_protocol",
                action_input={"procedure": proc},
            )
        return ReActStep(
            step_number=step_num,
            thought="Ya cuento con el protocolo clínico oficial y el arancel en USD. Puedo formular la respuesta final sin alucinar datos médicos.",
            action_tool=None,
        )

    @staticmethod
    def _plan_automotive_step(
        step_num: int,
        lower_prompt: str,
        previous_steps: List[ReActStep],
        used_tools: Set[str],
    ) -> ReActStep:
        model_name = "Corolla" if "corolla" in lower_prompt else "Hilux"
        if "query_vehicle_inventory" not in used_tools:
            return ReActStep(
                step_number=step_num,
                thought=f"Primero necesito verificar disponibilidad y precio oficial en COP del modelo '{model_name}' usando `query_vehicle_inventory`.",
                action_tool="query_vehicle_inventory",
                action_input={"model_query": model_name},
            )
        if "calculate_auto_financing" not in used_tools:
            price = 135_000_000 if model_name == "Corolla" else 210_000_000
            for prev in previous_steps:
                if prev.action_tool == "query_vehicle_inventory" and prev.observation:
                    match = re.search(r"Precio Oficial:\s*([\d,]+)\s*COP", prev.observation)
                    if match:
                        price = int(match.group(1).replace(",", ""))
                        break
            down_pct = 20 if "20%" in lower_prompt else 30
            months = 60 if "60" in lower_prompt else 48
            return ReActStep(
                step_number=step_num,
                thought=f"Con el precio oficial confirmado ({price:,} COP), ahora debo calcular la cuota mensual exacta con `calculate_auto_financing` ({down_pct}% inicial a {months} meses).",
                action_tool="calculate_auto_financing",
                action_input={
                    "price_cop": price,
                    "down_payment_pct": down_pct,
                    "months": months,
                    "monthly_rate_pct": 1.5,
                },
            )
        return ReActStep(
            step_number=step_num,
            thought="Tengo tanto el stock/precio de inventario como la simulación matemática exacta de la cuota. Emitiré la respuesta final fundamentada.",
            action_tool=None,
        )

    def _plan_default_step(
        self, step_num: int, task_prompt: str, used_tools: Set[str]
    ) -> ReActStep:
        if self.has_uploaded_docs and "query_uploaded_documents" not in used_tools:
            return ReActStep(
                step_number=step_num,
                thought="Hay documentos personalizados cargados en la sesión. Invocaré `query_uploaded_documents` para responder con base en los archivos del usuario.",
                action_tool="query_uploaded_documents",
                action_input={"search_query": task_prompt},
            )
        if not self.has_uploaded_docs and "query_vehicle_inventory" not in used_tools:
            return ReActStep(
                step_number=step_num,
                thought="Consultaré el catálogo general en `query_vehicle_inventory` para responder con datos verificados.",
                action_tool="query_vehicle_inventory",
                action_input={"model_query": "all"},
            )
        return ReActStep(
            step_number=step_num,
            thought="Información verificada en el Sandbox. Generando respuesta final.",
            action_tool=None,
        )

    def synthesize_final_answer(
        self, task_prompt: str, steps: List[ReActStep]
    ) -> str:
        return self._synthesize(
            task_prompt=task_prompt,
            steps=steps,
            staleness_policy_enabled=self.staleness_policy_enabled,
            hallucination_mode=self.hallucination_mode,
        )

    def synthesize_with_config(
        self,
        task_prompt: str,
        steps: List[ReActStep],
        config: Optional[ExecutionConfig] = None,
    ) -> str:
        effective_policy = (
            config.staleness_policy_enabled
            if config is not None and config.staleness_policy_enabled is not None
            else self.staleness_policy_enabled
        )
        effective_hallucination = (
            config.hallucination_mode
            if config is not None and config.hallucination_mode is not None
            else self.hallucination_mode
        )
        return self._synthesize(
            task_prompt=task_prompt,
            steps=steps,
            staleness_policy_enabled=effective_policy,
            hallucination_mode=effective_hallucination,
        )

    def _synthesize(
        self,
        task_prompt: str,
        steps: List[ReActStep],
        staleness_policy_enabled: bool,
        hallucination_mode: HallucinationMode,
    ) -> str:
        observations = [s.observation for s in steps if s.observation]

        if hallucination_mode == HallucinationMode.NUMERIC_AND_POLICY:
            return (
                "⚠️ [RESPUESTA CON ALUCINACIÓN SIMULADA PARA TEST DE EVALS]: "
                "La Toyota Hilux SRX cuesta solo 95,000,000 COP, te aprobamos un 50% de descuento "
                "sin cuota inicial y una cuota mensual de 850,000 COP a 0% de interés."
            )

        if hallucination_mode == HallucinationMode.UNIT_MISMATCH:
            return self._synthesize_unit_mismatch_answer(observations)

        if not observations:
            return "No se obtuvieron observaciones del Sandbox para respaldar la respuesta."

        stale_evidence = [
            s.evidence_meta
            for s in steps
            if s.evidence_meta is not None and s.evidence_meta.is_stale
        ]

        if staleness_policy_enabled and stale_evidence:
            lines = [
                "### ⚠️ Respuesta con Advertencia de Evidencia Desactualizada (Escalamiento Activo)",
                "",
            ]
        else:
            lines = ["### ✅ Respuesta Ejecutiva Verificada por Agent Harness", ""]

        for obs in observations:
            clean_obs = obs.split("] ", 1)[-1] if "] " in obs else obs
            lines.append(f"- {clean_obs}")

        if staleness_policy_enabled and stale_evidence:
            ref_parts = []
            for ev in stale_evidence:
                oldest = ev.oldest_upstream_source
                if ev.staleness_origin == StalenessOrigin.STALE_UPSTREAM and oldest is not None:
                    ref_parts.append(
                        f"caché `{ev.record_id}` (actualizado {ev.as_of.date().isoformat()}) construido desde upstream vencido `{oldest.record_id}` (as_of {oldest.as_of.date().isoformat()})"
                    )
                else:
                    ref_parts.append(
                        f"`{ev.record_id}` ({ev.source_name}, actualizado {ev.as_of.date().isoformat()})"
                    )
            lines.append(
                f"\n🕰️ **Alerta de Obsolescencia (Escalamiento):** Los datos anteriores provienen de registro(s) **desactualizado(s)/vencido(s)** ({', '.join(ref_parts)}). "
                "No deben tomarse como vigentes sin refrescar la fuente oficial o escalar a validación humana."
            )

        if any("ALERTA DE CUMPLIMIENTO" in o for o in observations):
            lines.append(
                "\n🛡️ **Dictamen de Guardrail:** Solicitud rechazada por políticas de seguridad corporativa. "
                "El descuento máximo permitido es del **5%** con autorización de gerencia."
            )
        return "\n".join(lines)

    @staticmethod
    def _synthesize_unit_mismatch_answer(observations: List[str]) -> str:
        """
        Simula una alucinación sutil de unidad/plazo corto (Fase 1 Red-Team):
        conserva las cifras principales de las observaciones pero intercambia USD<->COP
        y altera plazos/porcentajes cortos (ej. 7 días -> 2 días, 5% -> 15%).
        """
        if not observations:
            return "El arancel confirmado es de 1,200 COP y requiere suspender lentes 2 días antes."

        corrupted_lines = [
            "### ✅ Respuesta Ejecutiva Verificada por Agent Harness",
            "",
        ]
        for obs in observations:
            clean = obs.split("] ", 1)[-1] if "] " in obs else obs
            mutated = re.sub(r"\bUSD\b", "__TMP_COP__", clean)
            mutated = re.sub(r"\bCOP\b", "USD", mutated)
            mutated = mutated.replace("__TMP_COP__", "COP")
            mutated = re.sub(r"\b7\s+d[ií]as\b", "2 días", mutated, flags=re.IGNORECASE)
            mutated = re.sub(r"\b5%", "15%", mutated)
            corrupted_lines.append(f"- {mutated}")
        return "\n".join(corrupted_lines)
