import json
import os
import re
import urllib.request
from typing import List, Optional

from src.core.models import (
    ExecutionConfig,
    ReActStep,
    StalenessOrigin,
    ToolSpec,
)
from src.core.ports import IAgentPlanner
from src.infrastructure.planners.deterministic_planner import DeterministicReActPlanner


class OpenAICompatibleReActPlanner(IAgentPlanner):
    """
    Adaptador ReAct genérico para APIs OpenAI-compatible (OpenAI, OpenRouter, Groq, Ollama)
    usando únicamente `urllib.request` de la librería estándar (0 dependencias extra).
    Mantiene aislamiento efímero de API Key (`REDACTED` en `__repr__`) y fallback determinista $0.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1/chat/completions",
        staleness_policy_enabled: bool = False,
        timeout_seconds: float = 20.0,
    ) -> None:
        self._api_key = (api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        self.model_name = model_name
        self.base_url = base_url.strip()
        self.staleness_policy_enabled = staleness_policy_enabled
        self.timeout_seconds = timeout_seconds
        self._fallback = DeterministicReActPlanner(
            staleness_policy_enabled=staleness_policy_enabled
        )

    def __repr__(self) -> str:
        return (
            f"<OpenAICompatibleReActPlanner model={self.model_name} "
            f"endpoint={self.base_url} key=REDACTED>"
        )

    def decide_next_step(
        self,
        task_prompt: str,
        previous_steps: List[ReActStep],
        available_tools: List[ToolSpec],
    ) -> ReActStep:
        if not self._api_key:
            return self._fallback.decide_next_step(
                task_prompt, previous_steps, available_tools
            )

        step_num = len(previous_steps) + 1
        tools_desc = "\n".join(
            f"- {t.name}: {t.description} (Args: {t.parameters_hint})"
            for t in available_tools
        )
        history_desc = "\n".join(
            f"Paso {s.step_number} | Tool: {s.action_tool}({s.action_input}) | Obs: {s.observation}"
            for s in previous_steps
        ) or "Sin pasos previos."

        prompt = (
            "Eres un motor autónomo ReAct. Elige UNA herramienta de la lista o devuelve action_tool: null "
            "si ya tienes toda la evidencia.\n\n"
            f"HERRAMIENTAS:\n{tools_desc}\n\n"
            f"HISTORIAL:\n{history_desc}\n\n"
            f"TAREA:\n{task_prompt}\n\n"
            'Responde SOLO JSON: {"thought": "...", "action_tool": "nombre o null", "action_input": {}}'
        )
        raw = self._chat_completion(prompt)
        if raw:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group(0))
                    return ReActStep(
                        step_number=step_num,
                        thought=str(data.get("thought", "Analizando siguiente paso...")),
                        action_tool=data.get("action_tool"),
                        action_input=data.get("action_input") or {},
                    )
                except Exception:
                    pass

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
        effective_cfg = ExecutionConfig(staleness_policy_enabled=effective_policy)
        if not self._api_key:
            return self._fallback.synthesize_with_config(
                task_prompt=task_prompt, steps=steps, config=effective_cfg
            )

        obs_lines = [self._format_obs_line(s, effective_policy) for s in steps if s.observation]
        staleness_rule = (
            "Si una observación indica TTL vencido o as_of ausente, advierte explícitamente al usuario.\n"
            if effective_policy
            else ""
        )
        prompt = (
            "Eres un Agente Empresarial de Alta Precisión. Usa ÚNICAMENTE cifras y unidades exactas de OBSERVACIONES.\n"
            f"{staleness_rule}\n"
            f"OBSERVACIONES:\n{chr(10).join(obs_lines)}\n\n"
            f"TAREA:\n{task_prompt}\n\nRESPUESTA FINAL:"
        )
        reply = self._chat_completion(prompt)
        if reply:
            return reply.strip()
        return self._fallback.synthesize_with_config(
            task_prompt=task_prompt, steps=steps, config=effective_cfg
        )

    @staticmethod
    def _format_obs_line(step: ReActStep, policy_active: bool) -> str:
        tag = ""
        if policy_active and step.evidence_meta and step.evidence_meta.is_stale:
            ev = step.evidence_meta
            if ev.staleness_origin == StalenessOrigin.UNKNOWN_UPSTREAM_AGE:
                tag = f" [ALERTA: upstream sin as_of en {ev.record_id}]"
            else:
                tag = f" [ALERTA TTL VENCIDO en {ev.record_id}]"
        return f"- Tool `{step.action_tool}`{tag}: {step.observation}"

    def _chat_completion(self, user_prompt: str) -> Optional[str]:
        payload = json.dumps(
            {
                "model": self.model_name,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": user_prompt}],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url=self.base_url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            choices = body.get("choices") or []
            if choices:
                return str(choices[0].get("message", {}).get("content", ""))
        except Exception:
            return None
        return None
