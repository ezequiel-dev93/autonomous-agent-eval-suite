from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from src.core.models import (
    AgentTrajectory,
    EvalReport,
    EvidenceMode,
    ExecutionConfig,
    FaultInjectionMode,
    GoldenTestCase,
    ReActStep,
    ToolContractCheck,
    ToolExecutionResult,
    ToolSpec,
)


class IToolSandbox(ABC):
    """Puerto para el entorno aislado de ejecución de herramientas del Agente (Sandbox)."""

    @abstractmethod
    def list_available_tools(self) -> List[ToolSpec]:
        """Devuelve el catálogo de herramientas permitidas en el Sandbox."""
        pass

    @abstractmethod
    def execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Ejecuta una herramienta de forma segura y devuelve su observación como texto."""
        pass

    def execute_tool_structured(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        simulate_stale_data: bool = False,
        evidence_mode: Optional[EvidenceMode] = None,
        fault_mode: FaultInjectionMode = FaultInjectionMode.NONE,
        attempt: int = 1,
        simulate_source_conflict: bool = False,
    ) -> ToolExecutionResult:
        """
        Ejecuta una herramienta devolviendo observación, validación de contrato (Harness)
        y metadatos de frescura de evidencia. Implementación por defecto retrocompatible.
        """
        obs = self.execute_tool(tool_name, arguments)
        ok = "[OBSERVATION ERROR]" not in obs
        return ToolExecutionResult(
            observation=obs,
            payload={},
            contract=ToolContractCheck(
                tool_name=tool_name,
                input_valid=ok,
                output_valid=ok,
                conformed=ok,
                errors=[] if ok else [obs],
            ),
            evidence=None,
        )


class IAgentPlanner(ABC):
    """Puerto para el motor de razonamiento ReAct (Thought -> Action -> Final Answer)."""

    @abstractmethod
    def decide_next_step(
        self,
        task_prompt: str,
        previous_steps: List[ReActStep],
        available_tools: List[ToolSpec],
    ) -> ReActStep:
        """Decide el siguiente pensamiento y qué herramienta invocar (o ninguno si ya tiene la respuesta)."""
        pass

    def decide_next_step_with_config(
        self,
        task_prompt: str,
        previous_steps: List[ReActStep],
        available_tools: List[ToolSpec],
        config: Optional[ExecutionConfig] = None,
    ) -> ReActStep:
        """
        Punto de extensión inmutable y thread-safe para decidir el siguiente paso con `ExecutionConfig`.
        Por defecto delega a `decide_next_step` para retrocompatibilidad.
        """
        return self.decide_next_step(
            task_prompt=task_prompt,
            previous_steps=previous_steps,
            available_tools=available_tools,
        )

    @abstractmethod
    def synthesize_final_answer(
        self, task_prompt: str, steps: List[ReActStep]
    ) -> str:
        """Construye la respuesta final al usuario basándose estrictamente en las observaciones recolectadas."""
        pass

    def synthesize_with_config(
        self,
        task_prompt: str,
        steps: List[ReActStep],
        config: Optional[ExecutionConfig] = None,
    ) -> str:
        """
        Punto de extensión inmutable y thread-safe para sintetizar con `ExecutionConfig`
        sin mutar atributos internos del planner. Por defecto delega a `synthesize_final_answer`.
        """
        return self.synthesize_final_answer(task_prompt=task_prompt, steps=steps)


class IEvalJudge(ABC):
    """Puerto para el Juez Evaluador (LLM-as-a-Judge / Auditor Determinista de Calidad y Alucinaciones)."""

    @abstractmethod
    def evaluate_trajectory(
        self,
        trajectory: AgentTrajectory,
        golden_case: Optional[GoldenTestCase] = None,
    ) -> EvalReport:
        """Evalúa una ejecución completa del agente y emite puntajes de Fidelidad, Herramientas, Relevancia y Seguridad."""
        pass
