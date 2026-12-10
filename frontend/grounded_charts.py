"""Conservative extraction of labelled numeric values from retrieved passages."""

import re
from typing import Any

_ASSET_ID = re.compile(r"\b[A-Z]{1,5}-\d{2,4}\b", re.IGNORECASE)
_MEASUREMENT_LINE = re.compile(
    r"(?P<label>[A-Za-z][A-Za-z0-9 /()_-]{1,99}?)\s*[:=]\s*"
    r"(?P<value>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*"
    r"(?P<unit>bar|kPa|MPa|psi|°\s?[CF]|degrees?\s+(?:C|F|Celsius|Fahrenheit)"
    r"|rpm|Hz|days?|hours?|minutes?|mins?|seconds?|secs?|mm|cm|m|kg|kW|MW|V|A|L|%)"
    r"(?=$|[\s,.;)\]])",
    re.IGNORECASE,
)
_QUERY_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "between",
        "chart",
        "compare",
        "comparison",
        "create",
        "data",
        "document",
        "documents",
        "for",
        "from",
        "generate",
        "graph",
        "make",
        "of",
        "plot",
        "please",
        "show",
        "the",
        "to",
        "uploaded",
        "use",
        "value",
        "values",
        "versus",
        "visualize",
        "visualise",
        "with",
    }
)
_MEASUREMENT_MODIFIERS = frozenset(
    {"actual", "approved", "design", "maximum", "minimum", "normal", "operating", "rated"}
)
_SPECIFIC_MEASUREMENT_MODIFIERS = frozenset(
    {"actual", "approved", "design", "maximum", "minimum", "normal", "rated"}
)


def _query_terms(query: str) -> set[str]:
    without_assets = _ASSET_ID.sub(" ", query.casefold())
    return {
        word
        for word in re.findall(r"[a-z]+", without_assets)
        if word not in _QUERY_STOP_WORDS
    }


def _asset_segments(text: str) -> list[tuple[str | None, str]]:
    matches = list(_ASSET_ID.finditer(text))
    if not matches:
        return [(None, text)]

    segments: list[tuple[str | None, str]] = []
    current_asset = matches[0].group().upper()
    start = matches[0].start()
    for match in matches[1:]:
        next_asset = match.group().upper()
        if next_asset != current_asset:
            segments.append((current_asset, text[start : match.start()]))
            current_asset = next_asset
            start = match.start()
    segments.append((current_asset, text[start:]))
    return segments


def _normalize_unit(unit: str) -> str:
    normalized = " ".join(unit.casefold().split())
    return {
        "° c": "°C",
        "c": "°C",
        "degrees c": "°C",
        "degree c": "°C",
        "degrees celsius": "°C",
        "degree celsius": "°C",
        "° f": "°F",
        "f": "°F",
        "degrees f": "°F",
        "degree f": "°F",
        "degrees fahrenheit": "°F",
        "degree fahrenheit": "°F",
        "kpa": "kPa",
        "mpa": "MPa",
    }.get(normalized, normalized)


def extract_grounded_values(
    passages: list[dict[str, Any]],
    query: str,
) -> tuple[list[dict[str, Any]], str | None]:
    """Extract comparable, explicitly labelled values and their passage citations."""
    query_terms = _query_terms(query)
    measurement_terms = query_terms - _MEASUREMENT_MODIFIERS
    requested_modifiers = query_terms & _SPECIFIC_MEASUREMENT_MODIFIERS
    if not measurement_terms:
        return [], "Specify the measurement to chart, such as pressure or temperature."

    requested_assets = {match.group().upper() for match in _ASSET_ID.finditer(query)}
    by_measurement: dict[tuple[str | None, str], dict[str, Any]] = {}
    source_text_by_reference: dict[tuple[str, str, int], dict[str, Any]] = {}

    for passage in passages:
        filename = passage.get("filename")
        document_id = passage.get("document_id")
        chunk_index = passage.get("chunk_index")
        text = passage.get("chunk")
        if (
            not isinstance(filename, str)
            or not isinstance(document_id, str)
            or not isinstance(chunk_index, int)
            or not isinstance(text, str)
        ):
            raise TypeError("The retrieval response contained an invalid source passage.")

        for asset, segment in _asset_segments(text):
            if requested_assets and asset not in requested_assets:
                continue
            for line in segment.splitlines():
                match = _MEASUREMENT_LINE.fullmatch(line.strip().lstrip("-* "))
                if match is None:
                    continue
                label = " ".join(match.group("label").split()).strip(" -:")
                label = _ASSET_ID.sub("", label).strip(" -:")
                label = re.sub(
                    r"\s+for this fictional test scenario$",
                    "",
                    label,
                    flags=re.IGNORECASE,
                )
                label_terms = set(re.findall(r"[a-z]+", label.casefold()))
                if not measurement_terms.intersection(label_terms):
                    continue
                if requested_modifiers and not requested_modifiers.intersection(
                    label_terms
                ):
                    continue

                value = float(match.group("value").replace(",", ""))
                unit = _normalize_unit(match.group("unit"))
                key = (asset, label.casefold())
                candidate = by_measurement.get(key)
                if candidate is None:
                    candidate = {
                        "asset": asset,
                        "label": label,
                        "value": value,
                        "unit": unit,
                        "sources": [],
                    }
                    by_measurement[key] = candidate
                elif candidate["value"] != value or candidate["unit"] != unit:
                    return [], (
                        f"Retrieved sources disagree about {label}"
                        f"{f' for {asset}' if asset else ''}; no chart was generated."
                    )

                source_key = (document_id, filename, chunk_index)
                if source_key not in source_text_by_reference:
                    source = {
                        "filename": filename,
                        "document_id": document_id,
                        "chunk_index": chunk_index,
                        "passage": text,
                    }
                    source_text_by_reference[source_key] = source
                source = source_text_by_reference[source_key]
                if source not in candidate["sources"]:
                    candidate["sources"].append(source)

    values = list(by_measurement.values())
    if len(values) < 2:
        return [], (
            "At least two explicitly labelled numeric measurements are needed. "
            "Retrieved values must use the same unit; try a more specific query "
            "or index a source that states the missing values."
        )

    units = {value["unit"] for value in values}
    if len(units) != 1:
        return [], (
            "Retrieved measurements use different units and cannot be compared "
            "safely without an explicit unit conversion."
        )

    for value in values:
        asset = value.pop("asset")
        if asset:
            value["label"] = f"{asset} · {value['label']}"
    return values, None
