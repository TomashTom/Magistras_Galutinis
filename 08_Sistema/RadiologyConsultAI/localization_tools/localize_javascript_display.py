import json
import re
import shutil
import subprocess
from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter

APP = Path(__file__).resolve().parents[1]
WWW = APP / "RadiologyConsultAI.Web" / "wwwroot"
JS = WWW / "js"

LT = WWW / "localization" / "lt-LT.json"
EN = WWW / "localization" / "en-US.json"

lt = json.loads(LT.read_text(encoding="utf-8-sig"))
en = json.loads(EN.read_text(encoding="utf-8-sig"))

if set(lt) != set(en):
    raise RuntimeError("Resource mismatch")

groups = defaultdict(set)

for key, source in lt.items():
    target = en[key]

    if isinstance(source, str) and isinstance(target, str):
        groups[" ".join(source.split())].add(target)

dictionary = {
    source: next(iter(targets))
    for source, targets in groups.items()
    if len(targets) == 1
    and source
    and source != next(iter(targets))
}

MODULES = [
    "project-v6.js",
    "research-dashboard.js",
    "research-datasets.js",
    "research-methods.js",
    "research-architectures.js",
    "research-info.js"
]

STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

BACKUP = (
    APP / "localization_tools" /
    "backups" / f"javascript_{STAMP}"
)

# Restrict replacements to simple HTML elements
# inside single-line template literals.

TEMPLATE = re.compile(
    r"`(?:\\.|[^`\\\r\n])*`"
)

HTML_TEXT = re.compile(
    r"(<(?:h[1-6]|span|strong|small|p|th|td|label|button|div)"
    r"\b[^<>]*>)([^<>{}$`]+)(</[a-zA-Z0-9]+>)",
    re.IGNORECASE
)

COMMENT = re.compile(
    r"/\*[\s\S]*?\*/|^[ \t]*//[^\r\n]*",
    re.MULTILINE
)

changes = {}
counts = Counter()
used = set()
missing_files = []

def transform(content, filename):

    def replace_template(match):

        template = match.group()

        # Skip nested expressions and complex templates.
        if "${" in template:
            return template

        def replace_html(item):

            opening, raw, closing = item.groups()

            source = " ".join(raw.split())

            if source not in dictionary:
                return item.group()

            if not re.search(
                r"[ąčęėįšųūžĄČĘĖĮŠŲŪŽ]",
                source
            ):
                return item.group()

            leading = raw[:len(raw) - len(raw.lstrip())]
            trailing = raw[len(raw.rstrip()):]

            argument = json.dumps(
                source,
                ensure_ascii=False
            )

            expression = (
                "${window.RCLocalization?.translate("
                + argument
                + ") ?? "
                + argument
                + "}"
            )

            counts[filename] += 1
            used.add(source)

            return (
                opening + leading +
                expression + trailing + closing
            )

        return HTML_TEXT.sub(replace_html, template)

    parts = []
    position = 0

    for match in COMMENT.finditer(content):

        parts.append(
            TEMPLATE.sub(
                replace_template,
                content[position:match.start()]
            )
        )

        parts.append(match.group())
        position = match.end()

    parts.append(
        TEMPLATE.sub(
            replace_template,
            content[position:]
        )
    )

    return "".join(parts)

for filename in MODULES:

    path = JS / filename

    if not path.exists():
        missing_files.append(filename)
        continue

    original = path.read_bytes().decode("utf-8-sig")
    updated = transform(original, filename)

    if updated != original:
        changes[path] = updated

print("\n=== JAVASCRIPT DISPLAY LOCALIZATION ===")

for filename in MODULES:
    print(f"{filename}: {counts[filename]} replacements")

if missing_files:
    print("Missing files:", ", ".join(missing_files))

if not changes:
    print("STATUS: NO MATCHING SAFE TEMPLATES")
    raise SystemExit(0)

node = shutil.which("node")

for path in changes:

    destination = BACKUP / path.relative_to(APP)
    destination.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy2(path, destination)

try:

    for path, content in changes.items():
        path.write_bytes(content.encode("utf-8"))

    if node:

        for path in changes:

            result = subprocess.run(
                [node, "--check", str(path)],
                capture_output=True,
                text=True
            )

            if result.returncode != 0:
                raise RuntimeError(
                    f"JavaScript syntax error: {path.name}\n"
                    + result.stderr
                )

        syntax_status = "PASS"

    else:
        syntax_status = "NOT CHECKED - Node.js unavailable"

except Exception:

    for path in changes:
        shutil.copy2(
            BACKUP / path.relative_to(APP),
            path
        )

    print("STATUS: ROLLED BACK")
    raise

print("\n=== SUMMARY ===")
print("Modules inspected:", len(MODULES) - len(missing_files))
print("Modified files:", len(changes))
print("Total replacements:", sum(counts.values()))
print("Unique translated texts:", len(used))
print("JavaScript syntax:", syntax_status)
print("JSON research data: UNCHANGED")
print("Database: UNCHANGED")
print("Backups:", BACKUP)
print("STATUS: APPLIED")
