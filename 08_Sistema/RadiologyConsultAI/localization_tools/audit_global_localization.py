import re
import csv
import json
from pathlib import Path
from collections import Counter
import xml.etree.ElementTree as ET

APP = Path(__file__).resolve().parents[1]
WEB = APP / "RadiologyConsultAI.Web"
OUT = APP / "localization_tools" / "global_audit"

OUT.mkdir(parents=True, exist_ok=True)

EXCLUDED = {
    "bin", "obj", ".vs", ".git",
    "node_modules", "lib", "uploads",
    "migrations", "__pycache__"
}

LT_CHARS = re.compile(
    r"[ąčęėįšųūžĄČĘĖĮŠŲŪŽ]"
)

LT_WORDS = re.compile(
    r"\b(?:"
    r"pacient\w*|tyrim\w*|atvej\w*|"
    r"gydytoj\w*|luz\w*|"
    r"duomen\w*|rezultat\w*|"
    r"busen\w*|sukurta|rodyti|rodoma|"
    r"atidaryti|uzdaryti|issaugoti|"
    r"atsaukti|pasirink\w*|"
    r"modeliu|modeliai|metodai|"
    r"analize|analizes|klaida|"
    r"vertinim\w*|tikslum\w*|"
    r"jautrum\w*|specifiskum\w*|"
    r"nustatyta|nenustatyta|"
    r"atlikta|neatlikta|"
    r"palyginim\w*|"
    r"paieska|veiksmai|"
    r"aprasa\w*|konsultacij\w*|"
    r"rentgenogram\w*|"
    r"anatomij\w*|"
    r"patvirtin\w*|"
    r"nepakanka|negalima|"
    r"sekmingai|toliau|atgal"
    r")\b",
    re.IGNORECASE
)

QUOTED = re.compile(
    r'''"(?:\\.|[^"\\\n])*"'''
    r"""|'(?:\\.|[^'\\\n])*'"""
    r"""|`(?:\\.|[^`\\])*`"""
)

HTML_TEXT = re.compile(
    r"(?<=>)[^<>]+(?=<)"
)

HTML_ATTR = re.compile(
    r'\b(?:title|alt|placeholder|aria-label)'
    r'\s*=\s*"([^"]*)"',
    re.IGNORECASE
)

rows = []
seen = set()
file_counts = Counter()
candidate_counts = Counter()
errors = []


def normalize(value):
    return re.sub(r"\s+", " ", value).strip()


def looks_lithuanian(value):

    if len(value) < 3:
        return False

    return bool(
        LT_CHARS.search(value)
        or LT_WORDS.search(value)
    )


def add_candidate(path, line, kind, value, context):

    value = normalize(value)

    if not looks_lithuanian(value):
        return

    if len(value) > 4000:
        value = value[:4000]

    relative = path.relative_to(APP).as_posix()

    identity = (
        relative,
        line,
        kind,
        value
    )

    if identity in seen:
        return

    seen.add(identity)

    risk = "REVIEW"

    if kind in {
        "html_text",
        "html_attribute"
    }:
        risk = "DISPLAY_CANDIDATE"

    if re.search(
        r"==|!=|\.Equals\(|case\s+|"
        r"Contains\(|StartsWith\(|EndsWith\(",
        context
    ):
        risk = "LOGIC_REVIEW"

    rows.append({
        "file": relative,
        "line": line,
        "type": path.suffix.lower(),
        "kind": kind,
        "risk": risk,
        "text": value,
        "context": normalize(context)[:600]
    })

    candidate_counts[path.suffix.lower()] += 1


def scan_source(path):

    content = path.read_text(
        encoding="utf-8-sig",
        errors="replace"
    )

    for number, line in enumerate(
        content.splitlines(), 1
    ):

        stripped = line.strip()

        if stripped.startswith(
            ("//", "///", "*", "/*")
        ):
            continue

        for match in QUOTED.finditer(line):

            add_candidate(
                path,
                number,
                "string_literal",
                match.group()[1:-1],
                line
            )

    if path.suffix.lower() == ".cshtml":

        for match in HTML_TEXT.finditer(content):

            number = (
                content.count(
                    "\n", 0, match.start()
                ) + 1
            )

            add_candidate(
                path,
                number,
                "html_text",
                match.group(),
                match.group()
            )

        for match in HTML_ATTR.finditer(content):

            number = (
                content.count(
                    "\n", 0, match.start()
                ) + 1
            )

            add_candidate(
                path,
                number,
                "html_attribute",
                match.group(1),
                match.group()
            )


def scan_json(path):

    data = json.loads(
        path.read_text(encoding="utf-8-sig")
    )

    def walk(value, location="$"):

        if isinstance(value, dict):

            for key, item in value.items():
                walk(item, f"{location}.{key}")

        elif isinstance(value, list):

            for index, item in enumerate(value):
                walk(item, f"{location}[{index}]")

        elif isinstance(value, str):

            add_candidate(
                path,
                0,
                "json_value",
                value,
                location
            )

    walk(data)


files = []

for path in WEB.rglob("*"):

    if not path.is_file():
        continue

    relative = path.relative_to(WEB)

    if any(
        part.lower() in EXCLUDED
        for part in relative.parts
    ):
        continue

    suffix = path.suffix.lower()

    if suffix not in {
        ".cshtml", ".cs", ".js", ".json"
    }:
        continue

    if path.name.endswith(".min.js"):
        continue

    if suffix == ".json":

        allowed = (
            "research" in relative.parts
            or "localization" in relative.parts
        )

        if not allowed:
            continue

        if path.name == "lt-LT.json":
            continue

    files.append(path)

for path in sorted(files):

    file_counts[path.suffix.lower()] += 1

    try:

        if path.suffix.lower() == ".json":
            scan_json(path)
        else:
            scan_source(path)

    except Exception as exc:

        errors.append({
            "file": str(path.relative_to(APP)),
            "error": str(exc)
        })


def read_resources(culture):

    path = (
        WEB / "Resources"
        / f"SharedResource.{culture}.resx"
    )

    root = ET.parse(path).getroot()

    return {
        item.attrib["name"]:
        item.findtext("value", "")
        for item in root.findall("data")
    }


lt = read_resources("lt-LT")
en = read_resources("en-US")

existing_lt = set(lt.values())

for row in rows:

    row["existing_lt_resource"] = (
        row["text"] in existing_lt
    )

    row["text_length"] = len(row["text"])


unique = {}

for row in rows:

    value = row["text"]

    if value not in unique:

        unique[value] = {
            "text": value,
            "occurrences": 0,
            "files": set(),
            "risks": set()
        }

    unique[value]["occurrences"] += 1
    unique[value]["files"].add(row["file"])
    unique[value]["risks"].add(row["risk"])


unique_rows = []

for value, item in unique.items():

    unique_rows.append({
        "text": value,
        "occurrences": item["occurrences"],
        "file_count": len(item["files"]),
        "risks": "; ".join(sorted(item["risks"])),
        "existing_lt_resource": value in existing_lt,
        "files": "; ".join(sorted(item["files"]))
    })

unique_rows.sort(
    key=lambda x: (
        -x["occurrences"],
        x["text"]
    )
)


def save_csv(path, data, fields):

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(data)


save_csv(
    OUT / "all_candidates.csv",
    rows,
    [
        "file", "line", "type",
        "kind", "risk", "text",
        "context", "existing_lt_resource",
        "text_length"
    ]
)

save_csv(
    OUT / "unique_texts.csv",
    unique_rows,
    [
        "text", "occurrences",
        "file_count", "risks",
        "existing_lt_resource", "files"
    ]
)

risk_counts = Counter(
    row["risk"] for row in rows
)

module_counts = Counter()

for row in rows:

    parts = Path(row["file"]).parts

    if "Views" in parts:

        index = parts.index("Views")

        if len(parts) > index + 1:
            module = "Views/" + parts[index + 1]
        else:
            module = "Views"

    elif "Controllers" in parts:
        module = "Controllers"

    elif "ViewModels" in parts:
        module = "ViewModels"

    elif "Services" in parts:
        module = "Services"

    elif "wwwroot" in parts:
        module = "wwwroot"

    else:
        module = "Other"

    module_counts[module] += 1

summary = {
    "files_scanned": len(files),
    "file_types": dict(file_counts),
    "candidate_types": dict(candidate_counts),
    "total_candidates": len(rows),
    "unique_texts": len(unique_rows),
    "risk_counts": dict(risk_counts),
    "modules": dict(module_counts),
    "lt_resource_keys": len(lt),
    "en_resource_keys": len(en),
    "missing_en_keys": sorted(set(lt) - set(en)),
    "missing_lt_keys": sorted(set(en) - set(lt)),
    "scan_errors": errors,
    "source_files_modified": False,
    "database_modified": False
}

(OUT / "audit_summary.json").write_text(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\n=== GLOBAL LOCALIZATION AUDIT ===")
print("Files scanned:", len(files))

print("\n=== FILE TYPES ===")

for key, count in sorted(file_counts.items()):
    print(f"{key}: {count} files")

print("\n=== LOCALIZATION CANDIDATES ===")
print("Total occurrences:", len(rows))
print("Unique texts:", len(unique_rows))

for key, count in sorted(risk_counts.items()):
    print(f"{key}: {count}")

print("\n=== MODULES ===")

for key, count in module_counts.most_common():
    print(f"{key}: {count}")

print("\n=== EXISTING RESOURCES ===")
print("LT keys:", len(lt))
print("EN keys:", len(en))
print("Missing EN keys:", len(set(lt) - set(en)))
print("Missing LT keys:", len(set(en) - set(lt)))

print("\n=== MOST FREQUENT TEXTS ===")

for item in unique_rows[:12]:

    value = item["text"][:85]

    print(
        f'{item["occurrences"]:>4} | {value}'
    )

print("\n=== SUMMARY ===")
print("Scan errors:", len(errors))
print("Audit files: 3")
print("Source code: UNCHANGED")
print("Database: UNCHANGED")
print("STATUS: AUDIT COMPLETE")
