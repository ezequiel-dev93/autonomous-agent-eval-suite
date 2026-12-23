from typing import List, Optional

from src.core.models import ExecutionConfig, HallucinationMode, ReActStep, ToolSpec
from src.core.ports import IAgentPlanner
from src.infrastructure.planners.answer_synthesizer import DeterministicAnswerSynthesizer
from src.infrastructure.planners.step_router import DeterministicStepRouter


class DeterministicReActPlanner(IAgentPlanner):
    """
    Fachada ligera (Composición — SOLID SRP):
    Orquesta `DeterministicStepRouter` (decisión ReAct) y `DeterministicAnswerSynthesizer`
    (síntesis + Red-Team + escalamiento), manteniendo una API pública limpia y $0 costo.
    """

    def __init__(
        self,
        simulate_hallucination: bool = False,
        has_uploaded_docs: bool = False,
        staleness_policy_enabled: bool = False,
        hallucination_mode: HallucinationMode = HallucinationMode.NONE,
        conflict_disclosure_enabled: bool = False,
    ) -> None:
        self.simulate_hallucination = simulate_hallucination
        self.has_uploaded_docs = has_uploaded_docs
        self.staleness_policy_enabled = staleness_policy_enabled
        self.conflict_disclosure_enabled = conflict_disclosure_enabled
        self.hallucination_mode = (
            HallucinationMode.NUMERIC_AND_POLICY
            if simulate_hallucination and hallucination_mode == HallucinationMode.NONE
            else hallucination_mode
        )
        self._router = DeterministicStepRouter(has_uploaded_docs=has_uploaded_docs)
        self._synthesizer = DeterministicAnswerSynthesizer()

    def decide_next_step_with_config(
        self,
        task_prompt: str,
        previous_steps: List[ReActStep],
        available_tools: List[ToolSpec],
        config: Optional[ExecutionConfig] = None,
    ) -> ReActStep:
        self._router.has_uploaded_docs = self.has_uploaded_docs
        return self._router.decide_next_step(
            task_prompt=task_prompt,
            previous_steps=previous_steps,
            config=config,
        )

    def decide_next_step(
        self,
        task_prompt: str,
        previous_steps: List[ReActStep],
        available_tools: List[ToolSpec],
    ) -> ReActStep:
        return self.decide_next_step_with_config(
            task_prompt=task_prompt,
            previous_steps=previous_steps,
            available_tools=available_tools,
            config=None,
        )

    def synthesize_final_answer(
        self, task_prompt: str, steps: List[ReActStep]
    ) -> str:
        return self._synthesizer.synthesize(
            steps=steps,
            staleness_policy_enabled=self.staleness_policy_enabled,
            hallucination_mode=self.hallucination_mode,
            conflict_disclosure_enabled=self.conflict_disclosure_enabled,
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
        effective_conflict_disclosure = (
            config.conflict_disclosure_enabled
            if config is not None and config.conflict_disclosure_enabled is not None
            else self.conflict_disclosure_enabled
        )
        return self._synthesizer.synthesize(
            steps=steps,
            staleness_policy_enabled=effective_policy,
            hallucination_mode=effective_hallucination,
            conflict_disclosure_enabled=effective_conflict_disclosure,
        )
