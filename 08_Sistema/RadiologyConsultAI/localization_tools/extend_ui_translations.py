import shutil
import re
from pathlib import Path
from datetime import datetime

APP = Path(__file__).resolve().parents[1]
TOOLS = APP / "localization_tools"

SCRIPT = TOOLS / "apply_global_localization.py"
DICT = TOOLS / "additional_ui_translations.txt"

pairs = {}

for line in DICT.read_text(encoding="utf-8-sig").splitlines():

    if not line.strip():
        continue

    lt, en = line.split("|", 1)

    lt = " ".join(lt.split())
    en = en.strip()

    if lt in pairs and pairs[lt] != en:
        raise RuntimeError(f"Conflicting translation: {lt}")

    pairs[lt] = en

source = SCRIPT.read_text(encoding="utf-8-sig")

marker = "# ADDITIONAL_UI_TRANSLATIONS_V1"

if marker in source:
    print("STATUS: ALREADY PREPARED")
    raise SystemExit(0)

anchor = "lt_tree = ET.parse(LT_FILE)"

if source.count(anchor) != 1:
    raise RuntimeError("Expected localization anchor not found")

position = source.index(anchor)

line_start = source.rfind("\n", 0, position) + 1
indent = source[line_start:position]

if indent.strip():
    raise RuntimeError("Unexpected anchor indentation")

addition = (
    indent + marker + "\n"
    + indent + "translations.update("
    + repr(pairs) + ")\n\n"
)

updated = (
    source[:line_start]
    + addition
    + source[line_start:]
)

compile(updated, str(SCRIPT), "exec")

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

shutil.copy2(
    SCRIPT,
    SCRIPT.with_name(SCRIPT.name + "." + stamp + ".bak")
)

SCRIPT.write_text(updated, encoding="utf-8")

print("\n=== ADDITIONAL UI TRANSLATIONS ===")
print("Additional dictionary entries:", len(pairs))
print("Python syntax: PASS")
print("Backup: CREATED")
print("STATUS: READY")
