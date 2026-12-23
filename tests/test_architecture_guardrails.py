import ast
import os
import sys
import unittest
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ValidationError

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.models import (
    EvalMetricScore,
    EvidenceFreshnessMeta,
    EvidenceMode,
    ExecutionConfig,
    ToolSpec,
)
from src.infrastructure.judges.deterministic_judge import DeterministicEvalJudge
from src.infrastructure.judges.evaluators import (
    EvalContext,
    EvalSignals,
    IMetricEvaluator,
)
from src.infrastructure.planners.deterministic_planner import DeterministicReActPlanner
from src.infrastructure.tools.enterprise_sandbox import EnterpriseToolSandbox
from src.infrastructure.tools.tool_contracts import BaseSandboxTool
from src.use_cases.run_agent_with_eval import RunAgentWithEvalUseCase

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")


def _iter_python_files(directory: str) -> List[str]:
    result: List[str] = []
    for root, _, files in os.walk(directory):
        for fname in sorted(files):
            if fname.endswith(".py"):
                result.append(os.path.join(root, fname))
    return result


def _imported_modules(filepath: str) -> List[str]:
    with open(filepath, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=filepath)
    modules: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
    return modules


class _PingInput(BaseModel):
    message: str = "pong"


class _PingOutput(BaseModel):
    reply: str


class _CustomPingTool(BaseSandboxTool):
    """Herramienta dummy para verificar extensibilidad OCP del Registry sin editar EnterpriseToolSandbox."""

    input_schema = _PingInput
    output_schema = _PingOutput

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="custom_ping_tool",
            description="Herramienta de prueba OCP",
            parameters_hint='{"message": "pong"}',
        )

    def _run(
        self,
        parsed_input: _PingInput,
        mode: EvidenceMode,
        now: datetime,
    ) -> Tuple[str, Dict[str, Any], Optional[EvidenceFreshnessMeta]]:
        obs = f"[OBSERVATION: custom_ping_tool] {parsed_input.message}"
        return obs, {"reply": parsed_input.message}, None


class _CustomZeroCostEvaluator(IMetricEvaluator):
    """Evaluador dummy para verificar extensibilidad OCP de DeterministicEvalJudge."""

    def evaluate(self, ctx: EvalContext, signals: EvalSignals) -> EvalMetricScore:
        return EvalMetricScore(
            metric_name="Custom OCP Metric",
            score=1.0,
            passed=True,
            reason="Evaluador inyectado sin modificar DeterministicEvalJudge.",
        )


class TestArchitectureAndSolidGuardrails(unittest.TestCase):
    """
    Guardrails automatizados de Arquitectura Hexagonal, SOLID y POO.
    Fallan inmediatamente en CI/CD si algún cambio rompe fronteras de capas,
    reintroduce métodos monolíticos o muta estado interno mediante reflexión.
    """

    MAX_FUNCTION_LINES = 120

    def test_hexagonal_core_has_zero_outer_layer_imports(self) -> None:
        forbidden_prefixes = (
            "src.infrastructure",
            "src.use_cases",
            "streamlit",
            "fastapi",
            "google.generativeai",
        )
        core_dir = os.path.join(SRC_ROOT, "core")
        for fpath in _iter_python_files(core_dir):
            for mod in _imported_modules(fpath):
                for prefix in forbidden_prefixes:
                    self.assertFalse(
                        mod.startswith(prefix),
                        f"Violación Hexagonal: {fpath} importa '{mod}'",
                    )

    def test_use_cases_depend_only_on_core_ports_and_models_dip(self) -> None:
        forbidden_prefixes = (
            "src.infrastructure",
            "streamlit",
            "fastapi",
            "google.generativeai",
        )
        uc_dir = os.path.join(SRC_ROOT, "use_cases")
        for fpath in _iter_python_files(uc_dir):
            for mod in _imported_modules(fpath):
                for prefix in forbidden_prefixes:
                    self.assertFalse(
                        mod.startswith(prefix),
                        f"Violación DIP: {fpath} importa adaptador concreto '{mod}'",
                    )

    def test_use_cases_never_mutate_adapters_with_setattr(self) -> None:
        uc_dir = os.path.join(SRC_ROOT, "use_cases")
        for fpath in _iter_python_files(uc_dir):
            with open(fpath, "r", encoding="utf-8") as fh:
                tree = ast.parse(fh.read(), filename=fpath)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    self.assertNotEqual(
                        node.func.id,
                        "setattr",
                        f"Violación de encapsulamiento: {fpath} usa setattr()",
                    )

    def test_srp_no_monolithic_methods_in_src(self) -> None:
        violations: List[str] = []
        for fpath in _iter_python_files(SRC_ROOT):
            with open(fpath, "r", encoding="utf-8") as fh:
                tree = ast.parse(fh.read(), filename=fpath)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.end_lineno is None:
                        continue
                    length = node.end_lineno - node.lineno + 1
                    if length > self.MAX_FUNCTION_LINES:
                        rel = os.path.relpath(fpath, PROJECT_ROOT)
                        violations.append(
                            f"{rel}:{node.name}() tiene {length} líneas (máx {self.MAX_FUNCTION_LINES})"
                        )
        self.assertEqual(
            violations,
            [],
            "Violación SRP — métodos monolíticos detectados:\n" + "\n".join(violations),
        )

    def test_execution_config_is_immutable_and_planner_state_is_not_mutated(self) -> None:
        cfg = ExecutionConfig(
            evidence_mode=EvidenceMode.STALE_DIRECT,
            staleness_policy_enabled=True,
        )
        with self.assertRaises(ValidationError):
            cfg.staleness_policy_enabled = False  # type: ignore[misc]

        sandbox = EnterpriseToolSandbox()
        planner = DeterministicReActPlanner(staleness_policy_enabled=False)
        judge = DeterministicEvalJudge()
        runner = RunAgentWithEvalUseCase(sandbox=sandbox, planner=planner, judge=judge)

        report = runner.execute(
            "¿Cuál es el precio de la Toyota Hilux SRX 2025?",
            config=cfg,
        )
        # El planner original NO debe haber sido mutado
        self.assertFalse(planner.staleness_policy_enabled)
        self.assertIn("desactualizado", report.trajectory.final_answer.lower())

    def test_ocp_sandbox_registry_accepts_new_tool_without_editing_sandbox(self) -> None:
        sandbox = EnterpriseToolSandbox()
        sandbox.register_tool(_CustomPingTool())
        res = sandbox.execute_tool_structured("custom_ping_tool", {"message": "hola"})
        self.assertTrue(res.contract.conformed)
        self.assertEqual(res.payload["reply"], "hola")
        self.assertIn("hola", res.observation)

    def test_ocp_judge_accepts_custom_metric_evaluators(self) -> None:
        sandbox = EnterpriseToolSandbox()
        planner = DeterministicReActPlanner()
        custom_judge = DeterministicEvalJudge(evaluators=[_CustomZeroCostEvaluator()])
        runner = RunAgentWithEvalUseCase(
            sandbox=sandbox, planner=planner, judge=custom_judge
        )
        report = runner.execute("¿Cuál es el precio de la Toyota Hilux SRX 2025?")
        self.assertEqual(len(report.metrics), 1)
        self.assertEqual(report.metrics[0].metric_name, "Custom OCP Metric")


if __name__ == "__main__":
    unittest.main()
