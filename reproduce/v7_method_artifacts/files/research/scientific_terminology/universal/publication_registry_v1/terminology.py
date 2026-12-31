from pathlib import Path
import csv

REGISTRY = Path(__file__).with_name("terminology_registry.csv")

with REGISTRY.open(encoding="utf-8-sig", newline="") as f:
    ROWS = list(csv.DictReader(f))

INDEX = {
    (
        r["scope"],
        r["source_table"],
        r["field"],
        r["technical_id"]
    ): r
    for r in ROWS
}

def scientific_name(
    technical_id,
    scope,
    source_table,
    field,
    language="lt",
    short=False,
    strict=True
):
    language = language.lower()

    if language not in {"lt", "en"}:
        raise ValueError("Language must be lt or en")

    key = (
        str(scope),
        str(source_table),
        str(field),
        str(technical_id)
    )

    row = INDEX.get(key)

    if row is None:
        if strict:
            raise KeyError(key)
        return str(technical_id)

    if row["status"] == "SEMANTIC_REVIEW_REQUIRED":
        if strict:
            raise ValueError(f"Unresolved terminology: {key}")
        return str(technical_id)

    column = (
        "plot_label_" if short else "name_"
    ) + language

    return row[column]

def translate_values(
    values,
    scope,
    source_table,
    field,
    language="lt",
    short=False,
    strict=True
):
    return [
        scientific_name(
            v, scope, source_table, field,
            language, short, strict
        )
        for v in values
    ]
