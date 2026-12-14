import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Dict, List, Set, Tuple


@dataclass(frozen=True)
class QuantityMatch:
    """Representa una cantidad normalizada `(valor, unidad)` extraída de texto."""

    value: str
    unit: str

    def format_human(self) -> str:
        return f"{self.value}%" if self.unit == "%" else f"{self.value} {self.unit}"


class QuantityExtractor:
    """
    Responsabilidad única (SRP): extraer y normalizar pares `(valor, unidad)` y cifras
    desde texto en español/inglés para auditoría determinista de grounding ($0).
    """

    _UNIT_ALIASES: Dict[str, str] = {
        "usd": "USD",
        "us$": "USD",
        "dólar": "USD",
        "dolar": "USD",
        "dólares": "USD",
        "dolares": "USD",
        "cop": "COP",
        "peso": "COP",
        "pesos": "COP",
        "%": "%",
        "por ciento": "%",
        "porciento": "%",
        "mes": "meses",
        "meses": "meses",
        "día": "días",
        "dia": "días",
        "días": "días",
        "dias": "días",
        "hora": "horas",
        "horas": "horas",
        "minuto": "minutos",
        "minutos": "minutos",
        "min": "minutos",
        "micra": "micras",
        "micras": "micras",
        "µm": "micras",
        "um": "micras",
        "unidad": "unidades",
        "unidades": "unidades",
        "uds": "unidades",
    }

    _UNIT_PATTERN = (
        r"(?:"
        r"%|"
        r"(?:us\$|usd|cop|por\s+ciento|porciento|"
        r"d[oó]lares|d[oó]lar|pesos|peso|"
        r"meses|mes|d[ií]as|d[ií]a|horas|hora|minutos|minuto|min|"
        r"micras|micra|µm|um|unidades|unidad|uds)"
        r"(?![a-zA-ZáéíóúñÁÉÍÓÚÑ])"
        r")"
    )

    _QUANTITY_REGEX = re.compile(
        rf"(?<![\w,\.])(\d+(?:,\d{{3}})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*({_UNIT_PATTERN})",
        re.IGNORECASE,
    )
    _BARE_NUMBER_REGEX = re.compile(r"\b\d[\d,\.]*\d\b")

    @classmethod
    def extract_quantities(cls, text: str) -> Set[QuantityMatch]:
        clean = cls._strip_markdown(text)
        matches: Set[QuantityMatch] = set()
        for raw_num, raw_unit in cls._QUANTITY_REGEX.findall(clean):
            norm_val = cls.normalize_number(raw_num)
            norm_unit = cls.normalize_unit(raw_unit)
            if norm_val and norm_unit:
                matches.add(QuantityMatch(value=norm_val, unit=norm_unit))
        return matches

    @classmethod
    def extract_significant_numbers(cls, text: str) -> Set[str]:
        clean = cls._strip_markdown(text)
        nums: Set[str] = set()
        for raw in cls._BARE_NUMBER_REGEX.findall(clean):
            if len(raw) >= 3:
                nums.add(cls.normalize_number(raw))
        return nums

    @classmethod
    def normalize_unit(cls, raw_unit: str) -> str:
        key = " ".join(raw_unit.strip().lower().split())
        return cls._UNIT_ALIASES.get(key, key)

    @staticmethod
    def normalize_number(raw_num: str) -> str:
        cleaned = raw_num.strip().replace(",", "")
        try:
            dec = Decimal(cleaned).normalize()
            text = format(dec, "f")
            if "." in text:
                text = text.rstrip("0").rstrip(".")
            return text
        except InvalidOperation:
            return cleaned

    @staticmethod
    def _strip_markdown(text: str) -> str:
        return text.replace("**", "").replace("__", "").replace("`", "")

    @staticmethod
    def index_units_by_value(quantities: Set[QuantityMatch]) -> Dict[str, Set[str]]:
        index: Dict[str, Set[str]] = {}
        for q in quantities:
            index.setdefault(q.value, set()).add(q.unit)
        return index

    @classmethod
    def find_grounding_gaps(
        cls, answer_text: str, observations_text: str
    ) -> Tuple[List[str], List[str], List[str]]:
        """
        Retorna `(unit_mismatches, ungrounded_quantities, ungrounded_bare_numbers)`.
        """
        ans_quantities = cls.extract_quantities(answer_text)
        obs_quantities = cls.extract_quantities(observations_text)
        obs_units_by_val = cls.index_units_by_value(obs_quantities)

        unit_mismatches: List[str] = []
        ungrounded_quantities: List[str] = []
        flagged_values: Set[str] = set()

        for q in sorted(ans_quantities, key=lambda x: (x.unit, x.value)):
            if q in obs_quantities:
                continue
            flagged_values.add(q.value)
            if q.value in obs_units_by_val:
                expected_units = "/".join(sorted(obs_units_by_val[q.value]))
                unit_mismatches.append(
                    f"{q.format_human()} (observado: {q.value} {expected_units})"
                )
            else:
                ungrounded_quantities.append(q.format_human())

        ans_nums = cls.extract_significant_numbers(answer_text)
        obs_nums = cls.extract_significant_numbers(observations_text)
        ungrounded_bare = sorted(
            num for num in ans_nums if num not in obs_nums and num not in flagged_values
        )
        return unit_mismatches, ungrounded_quantities, ungrounded_bare
