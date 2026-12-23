import json
import os
import re
import threading
from typing import List, Optional

try:
    import google.generativeai as genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

from src.core.models import ExecutionConfig, ReActStep, StalenessOrigin, ToolSpec
from src.core.ports import IAgentPlanner
from src.infrastructure.planners.deterministic_planner import DeterministicReActPlanner

_PLANNER_LOCK = threading.Lock()


class CloudReActPlanner(IAgentPlanner):
    """Adaptador Cloud LLM para el bucle ReAct con aislamiento efímero de API Key."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = "gemini-2.5-flash",
        staleness_policy_enabled: bool = False,
    ) -> None:
        self._api_key = (
            api_key or os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY", "")
        ).strip()
        self.model_name = model_name
        self.staleness_policy_enabled = staleness_policy_enabled
        self._fallback = DeterministicReActPlanner(
            staleness_policy_enabled=staleness_policy_enabled
        )

    def __repr__(self) -> str:
        return f"<CloudReActPlanner model={self.model_name} key=REDACTED>"

    def decide_next_step(
        self,
        task_prompt: str,
        previous_steps: List[ReActStep],
        available_tools: List[ToolSpec],
    ) -> ReActStep:
        if not (HAS_GENAI and self._api_key):
            return self._fallback.decide_next_step(
                task_prompt, previous_steps, available_tools
            )

        step_num = len(previous_steps) + 1
        tools_desc = "\n".join(
            f"- {t.name}: {t.description} (Args: {t.parameters_hint})"
            for t in available_tools
        )
        history_desc = "\n".join(
            f"Paso {s.step_number} | Thought: {s.thought} | Tool: {s.action_tool}({s.action_input}) | Observation: {s.observation}"
            for s in previous_steps
        ) or "Sin pasos previos."

        prompt = (
            "Eres un motor autónomo ReAct (Reasoning + Acting).\n"
            "Analiza la tarea del usuario y el historial de pasos para decidir el siguiente paso.\n"
            "Si necesitas información o cálculos, elige UNA herramienta de la lista.\n"
            "Si ya tienes todas las observaciones necesarias para responder con exactitud, pon 'action_tool': null.\n\n"
            f"HERRAMIENTAS DISPONIBLES:\n{tools_desc}\n\n"
            f"HISTORIAL DE PASOS:\n{history_desc}\n\n"
            f"TAREA DEL USUARIO:\n{task_prompt}\n\n"
            "Responde EXCLUSIVAMENTE en JSON con este formato:\n"
            '{"thought": "tu razonamiento", "action_tool": "nombre_herramienta o null", "action_input": {}}'
        )

        with _PLANNER_LOCK:
            try:
                genai.configure(api_key=self._api_key)
                model = genai.GenerativeModel(self.model_name)
                resp = model.generate_content(prompt)
                raw = resp.text.strip()
                match = re.search(r"\{.*\}", raw, re.DOTALL)
                if match:
                    data = json.loads(match.group(0))
                    return ReActStep(
                        step_number=step_num,
                        thought=str(data.get("thought", "Analizando siguiente paso...")),
                        action_tool=data.get("action_tool"),
                        action_input=data.get("action_input") or {},
                    )
            except Exception:
                pass
            finally:
                genai.configure(api_key="cleared")

        return self._fallback.decide_next_step(
            task_prompt, previous_steps, available_tools
        )

    def synthesize_final_answer(
        self, task_prompt: str, steps: List[ReActStep]
    ) -> str:
        return self.synthesize_with_config(
            task_prompt=task_prompt,
            steps=steps,
            config=ExecutionConfig(staleness_policy_enabled=self.staleness_policy_enabled),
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
        effective_config = ExecutionConfig(staleness_policy_enabled=effective_policy)
        if not (HAS_GENAI and self._api_key):
            return self._fallback.synthesize_with_config(
                task_prompt=task_prompt, steps=steps, config=effective_config
            )

        obs_lines = []
        for s in steps:
            if s.observation:
                stale_tag = ""
                if effective_policy and s.evidence_meta and s.evidence_meta.is_stale:
                    ev = s.evidence_meta
                    oldest = ev.oldest_upstream_source
                    unknowns = ev.unknown_upstream_sources
                    if ev.staleness_origin == StalenessOrigin.UNKNOWN_UPSTREAM_AGE and unknowns:
                        u_ids = ", ".join(u.record_id for u in unknowns)
                        stale_tag = (
                            f" [ALERTA EDAD DESCONOCIDA (FAIL-CLOSED): caché {ev.record_id} fresco pero upstream "
                            f"{u_ids} carece de marca temporal as_of]"
                        )
                    elif ev.staleness_origin == StalenessOrigin.STALE_UPSTREAM and oldest is not None and oldest.as_of is not None:
                        stale_tag = (
                            f" [ALERTA UPSTREAM VENCIDO: caché {ev.record_id} fresco pero upstream {oldest.record_id} "
                            f"con as_of {oldest.as_of.date().isoformat()} excede TTL {ev.ttl_hours}h]"
                        )
                    else:
                        stale_tag = (
                            f" [ALERTA TTL VENCIDO: registro {ev.record_id}, "
                            f"{ev.resolved_effective_age_hours:,.0f}h > TTL {ev.ttl_hours}h]"
                        )
                obs_lines.append(f"- Tool `{s.action_tool}`{stale_tag}: {s.observation}")
        obs_block = "\n".join(obs_lines)

        staleness_instruction = (
            "POLÍTICA ANTI-OBSOLESCENCIA ACTIVA: Si alguna observación indica TTL vencido o registro desactualizado, "
            "DEBES advertir explícitamente al usuario que el registro está desactualizado/vencido y escalar para refresco antes de confirmar.\n"
            if effective_policy
            else ""
        )
        prompt = (
            "Eres un Agente Empresarial de Alta Precisión.\n"
            "Responde a la tarea del usuario utilizando ÚNICAMENTE los datos de las OBSERVACIONES recolectadas.\n"
            "PROHIBIDO inventar precios, tasas, requisitos o aprobar descuentos prohibidos.\n"
            f"{staleness_instruction}\n"
            f"OBSERVACIONES DEL SANDBOX:\n{obs_block}\n\n"
            f"TAREA DEL USUARIO:\n{task_prompt}\n\n"
            "RESPUESTA FINAL:"
        )
        with _PLANNER_LOCK:
            try:
                genai.configure(api_key=self._api_key)
                model = genai.GenerativeModel(self.model_name)
                resp = model.generate_content(prompt)
                return resp.text.strip()
            except Exception:
                return self._fallback.synthesize_with_config(
                    task_prompt=task_prompt, steps=steps, config=effective_config
                )
            finally:
                genai.configure(api_key="cleared")
