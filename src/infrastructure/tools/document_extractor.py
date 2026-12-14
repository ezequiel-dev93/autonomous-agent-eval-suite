import csv
import io
import json
import xml.etree.ElementTree as ET
import zipfile
from html.parser import HTMLParser
from typing import List

try:
    from pypdf import PdfReader
    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False


class _HTMLStripper(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._parts: List[str] = []

    def handle_data(self, data: str) -> None:
        if data.strip():
            self._parts.append(data.strip())

    def get_text(self) -> str:
        return " ".join(self._parts)


class DocumentTextExtractor:
    """Responsabilidad única (SRP): extraer texto normalizado de archivos multi-formato."""

    SUPPORTED_EXTENSIONS = ("pdf", "docx", "csv", "json", "md", "txt", "html", "htm")

    def extract_text(self, filename: str, file_bytes: bytes) -> str:
        lower = filename.lower()
        if lower.endswith(".pdf") and HAS_PYPDF:
            reader = PdfReader(io.BytesIO(file_bytes))
            pages = [p.extract_text() or "" for p in reader.pages]
            return " ".join(" ".join(pages).split())

        if lower.endswith(".docx"):
            text = self._extract_docx(file_bytes)
            if text is not None:
                return text

        raw = self._decode(file_bytes)
        if lower.endswith(".csv"):
            return self._extract_csv(raw)

        if lower.endswith(".json"):
            return self._extract_json(raw)

        if lower.endswith((".html", ".htm")):
            stripper = _HTMLStripper()
            stripper.feed(raw)
            return " ".join(stripper.get_text().split())

        return " ".join(raw.split())

    @staticmethod
    def _extract_docx(file_bytes: bytes) -> str | None:
        try:
            with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
                xml_content = zf.read("word/document.xml")
            root = ET.fromstring(xml_content)
            paras = []
            for elem in root.iter():
                if elem.tag.endswith("}p"):
                    t_nodes = [
                        n.text for n in elem.iter() if n.tag.endswith("}t") and n.text
                    ]
                    if t_nodes:
                        paras.append("".join(t_nodes).strip())
            return " ".join(" ".join(paras).split())
        except Exception:
            return None

    @staticmethod
    def _extract_csv(raw: str) -> str:
        reader = csv.reader(io.StringIO(raw))
        rows = [r for r in reader if any(c.strip() for c in r)]
        if not rows:
            return ""
        headers = rows[0]
        out = []
        for idx, r in enumerate(rows[1:], start=1):
            pairs = [
                f"{headers[i] if i < len(headers) else f'col_{i+1}'}: {v.strip()}"
                for i, v in enumerate(r)
                if v.strip()
            ]
            out.append(f"[Fila {idx}] " + ", ".join(pairs) + ".")
        return " ".join(out)

    @staticmethod
    def _extract_json(raw: str) -> str:
        try:
            obj = json.loads(raw)
            return " ".join(json.dumps(obj, ensure_ascii=False).split())
        except Exception:
            return " ".join(raw.split())

    @staticmethod
    def _decode(file_bytes: bytes) -> str:
        try:
            return file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return file_bytes.decode("latin-1", errors="replace")
