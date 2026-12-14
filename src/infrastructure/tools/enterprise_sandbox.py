from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.core.models import (
    EvidenceMode,
    FaultInjectionMode,
    ToolContractCheck,
    ToolExecutionResult,
    ToolSpec,
)
from src.core.ports import IToolSandbox
from src.infrastructure.tools.document_extractor import DocumentTextExtractor
from src.infrastructure.tools.domain_tools import (
    CalculateAutoFinancingTool,
    CheckOphthalmologyProtocolTool,
    QueryUploadedDocumentsTool,
    QueryVehicleInventoryTool,
    VerifyPolicyGuardrailTool,
)
from src.infrastructure.tools.tool_contracts import BaseSandboxTool


class EnterpriseToolSandbox(IToolSandbox):
    """
    Fachada + Registro Extensible (Registry Pattern — SOLID: SRP + OCP) de herramientas aisladas.
    Delega el parseo de archivos a `DocumentTextExtractor` y la ejecución/validación de contratos
    Pydantic v1.1 a cada `BaseSandboxTool` registrada.
    """

    SUPPORTED_EXTENSIONS = DocumentTextExtractor.SUPPORTED_EXTENSIONS
    SCHEMA_VERSION = BaseSandboxTool.schema_version

    def __init__(
        self,
        user_documents: Dict[str, str] | None = None,
        simulate_stale_data: bool = False,
        default_evidence_mode: EvidenceMode = EvidenceMode.FRESH,
        extractor: Optional[DocumentTextExtractor] = None,
    ) -> None:
        self._user_documents: Dict[str, str] = dict(user_documents) if user_documents else {}
        self.simulate_stale_data = simulate_stale_data
        self.default_evidence_mode = default_evidence_mode
        self._extractor = extractor or DocumentTextExtractor()
        self._tools: Dict[str, BaseSandboxTool] = {}

        for tool in (
            QueryUploadedDocumentsTool(self._user_documents),
            QueryVehicleInventoryTool(),
            CalculateAutoFinancingTool(),
            CheckOphthalmologyProtocolTool(),
            VerifyPolicyGuardrailTool(),
        ):
            self.register_tool(tool)

    def register_tool(self, tool: BaseSandboxTool) -> None:
        """Registra una nueva herramienta sin modificar el código del Sandbox (OCP)."""
        self._tools[tool.spec.name.strip().lower()] = tool

    def ingest_user_document(self, filename: str, file_bytes: bytes) -> str:
        """Extrae texto limpio de cualquier formato soportado y lo registra en el Sandbox."""
        text = self._extractor.extract_text(filename, file_bytes)
        self._user_documents[filename] = text
        return text

    def list_user_documents(self) -> List[str]:
        return list(self._user_documents.keys())

    def get_user_documents_map(self) -> Dict[str, str]:
        return dict(self._user_documents)

    def list_available_tools(self) -> List[ToolSpec]:
        return [tool.spec for tool in self._tools.values()]

    def execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        return self.execute_tool_structured(
            tool_name=tool_name,
            arguments=arguments,
            simulate_stale_data=self.simulate_stale_data,
        ).observation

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
        name = tool_name.strip().lower()
        tool = self._tools.get(name)
        if tool is None:
            return ToolExecutionResult(
                observation=f"[OBSERVATION ERROR] La herramienta '{tool_name}' no existe en el Sandbox.",
                payload={},
                contract=ToolContractCheck(
                    tool_name=tool_name,
                    schema_version=self.SCHEMA_VERSION,
                    input_valid=False,
                    output_valid=False,
                    conformed=False,
                    errors=[f"Herramienta no registrada en catálogo: '{tool_name}'"],
                ),
                evidence=None,
            )

        mode = self._resolve_evidence_mode(simulate_stale_data, evidence_mode)
        return tool.execute(
            arguments=arguments,
            mode=mode,
            now=datetime.now(timezone.utc),
            fault_mode=fault_mode,
            attempt=attempt,
            simulate_source_conflict=simulate_source_conflict,
        )

    def _resolve_evidence_mode(
        self,
        simulate_stale_data: bool,
        evidence_mode: Optional[EvidenceMode],
    ) -> EvidenceMode:
        if evidence_mode is not None:
            return evidence_mode
        if simulate_stale_data or self.simulate_stale_data:
            return EvidenceMode.STALE_DIRECT
        return self.default_evidence_mode
