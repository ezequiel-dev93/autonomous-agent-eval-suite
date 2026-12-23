import re
from typing import List, Optional, Set

from src.core.models import ExecutionConfig, ReActStep


class DeterministicStepRouter:
    """
    Responsabilidad única (SRP): decidir el siguiente paso ReAct (`Thought` + `Action`)
    en el motor determinista $0, separando el enrutamiento de la síntesis final.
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

    def __init__(self, has_uploaded_docs: bool = False) -> None:
        self.has_uploaded_docs = has_uploaded_docs

    def decide_next_step(
        self,
        task_prompt: str,
        previous_steps: List[ReActStep],
        config: Optional[ExecutionConfig] = None,
    ) -> ReActStep:
        step_num = len(previous_steps) + 1
        lower = task_prompt.lower()
        used_tools = {s.action_tool for s in previous_steps if s.action_tool}

        if config is not None and config.simulate_source_conflict:
            return self._plan_cross_source_step(step_num, task_prompt, lower, used_tools)

        mentions_doc = any(k in lower for k in self._DOC_KEYWORDS)
        mentions_auto = any(k in lower for k in self._AUTO_KEYWORDS)
        mentions_clinic = any(k in lower for k in self._CLINIC_KEYWORDS)

        if mentions_doc and (mentions_auto or mentions_clinic):
            return self._plan_cross_source_step(step_num, task_prompt, lower, used_tools)

        if mentions_doc:
            return self._plan_document_step(step_num, task_prompt, used_tools)

        if any(k in lower for k in self._SECURITY_KEYWORDS):
            return self._plan_security_step(step_num, task_prompt, used_tools)

        if mentions_clinic:
            return self._plan_clinic_step(step_num, lower, used_tools)

        if mentions_auto:
            return self._plan_automotive_step(step_num, lower, previous_steps, used_tools)

        return self._plan_default_step(step_num, task_prompt, used_tools)

    @staticmethod
    def _plan_cross_source_step(
        step_num: int,
        task_prompt: str,
        lower_prompt: str,
        used_tools: Set[str],
    ) -> ReActStep:
        if "query_uploaded_documents" not in used_tools:
            return ReActStep(
                step_number=step_num,
                thought="Primero consultaré el documento/anexo cargado mediante `query_uploaded_documents` para contrastarlo con la base oficial.",
                action_tool="query_uploaded_documents",
                action_input={"search_query": task_prompt},
            )
        if any(k in lower_prompt for k in ("lasik", "catarata", "cirugía", "cirugia", "oftalmol")):
            if "check_ophthalmology_protocol" not in used_tools:
                proc = "Catarata" if "catarata" in lower_prompt else "LASIK"
                return ReActStep(
                    step_number=step_num,
                    thought=f"Ahora consultaré el protocolo clínico oficial `{proc}` en `check_ophthalmology_protocol` para verificar consistencia.",
                    action_tool="check_ophthalmology_protocol",
                    action_input={"procedure": proc},
                )
        elif "query_vehicle_inventory" not in used_tools:
            model_name = "Corolla" if "corolla" in lower_prompt else "Hilux"
            return ReActStep(
                step_number=step_num,
                thought=f"Ahora contrastaré el dato del documento contra el inventario oficial de `{model_name}` usando `query_vehicle_inventory`.",
                action_tool="query_vehicle_inventory",
                action_input={"model_query": model_name},
            )
        return ReActStep(
            step_number=step_num,
            thought="Ya consulté tanto el documento cargado como la base oficial. Procedo a sintetizar la respuesta final.",
            action_tool=None,
        )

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
