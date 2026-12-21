import json
import re
import shutil
from pathlib import Path
from datetime import datetime
from collections import defaultdict

APP = Path(__file__).resolve().parents[1]
WEB = APP / "RadiologyConsultAI.Web"
WWW = WEB / "wwwroot"

LT = WWW / "localization" / "lt-LT.json"
EN = WWW / "localization" / "en-US.json"

OUTPUT = WWW / "js" / "localization-extended.js"
LAYOUT = WEB / "Views" / "Shared" / "_Layout.cshtml"

lt = json.loads(LT.read_text(encoding="utf-8-sig"))
en = json.loads(EN.read_text(encoding="utf-8-sig"))

if set(lt) != set(en):
    raise RuntimeError("Resource mismatch")

groups = defaultdict(set)

for key, source in lt.items():

    target = en.get(key)

    if not isinstance(source, str):
        continue

    if not isinstance(target, str):
        continue

    if not source.strip() or not target.strip():
        continue

    groups[" ".join(source.split())].add(target)

dictionary = {
    source: next(iter(targets))
    for source, targets in groups.items()
    if len(targets) == 1
}

ambiguous = sum(
    len(targets) > 1
    for targets in groups.values()
)

script = r"""
(function () {
    "use strict";

    const base = window.RCLocalization;

    if (!base) {
        console.error("Base localization unavailable");
        return;
    }

    const translations = __DICTIONARY__;
    const missingTexts = new Set();

    const isEnglish = String(
        base.culture ||
        document.documentElement.lang ||
        "lt-LT"
    ).toLowerCase().startsWith("en");

    function translate(value) {

        if (value === null || value === undefined) {
            return value;
        }

        const source = String(value);

        if (!isEnglish) {
            return source;
        }

        const key = source.replace(/\s+/g, " ").trim();

        if (
            Object.prototype.hasOwnProperty.call(
                translations, key
            )
        ) {
            return translations[key];
        }

        if (key) {
            missingTexts.add(key);
        }

        return source;
    }

    function formatText(source, ...args) {

        return String(translate(source))
            .replace(/\{(\d+)\}/g, function (match, index) {

                const position = Number(index);

                return position < args.length
                    ? String(args[position])
                    : match;
            });
    }

    window.RCLocalization = Object.freeze({
        ...base,
        translate: translate,
        formatText: formatText,
        missingTexts: missingTexts
    });

})();
"""

script = script.replace(
    "__DICTIONARY__",
    json.dumps(dictionary, ensure_ascii=False, indent=2)
)

content = LAYOUT.read_bytes().decode("utf-8-sig")

pattern = re.compile(
    r'<script\b[^>]*src="[^"]*/js/localization\.js"'
    r'[^>]*>\s*</script>',
    re.IGNORECASE
)

matches = list(pattern.finditer(content))

if len(matches) != 1:
    raise RuntimeError(
        f"Expected one localization script, found {len(matches)}"
    )

if "localization-extended.js" in content:

    if not OUTPUT.exists():
        raise RuntimeError("Registered extension is missing")

    print("STATUS: ALREADY APPLIED")
    raise SystemExit(0)

match = matches[0]

tag = (
    '\n    <script '
    'src="~/js/localization-extended.js" '
    'asp-append-version="true" defer></script>'
)

updated = (
    content[:match.end()] +
    tag +
    content[match.end():]
)

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

backup = LAYOUT.with_name(
    LAYOUT.name + "." + stamp + ".bak"
)

shutil.copy2(LAYOUT, backup)

previous_output = (
    OUTPUT.read_bytes()
    if OUTPUT.exists()
    else None
)

try:

    OUTPUT.write_text(script, encoding="utf-8")
    LAYOUT.write_bytes(updated.encode("utf-8"))

except Exception:

    shutil.copy2(backup, LAYOUT)

    if previous_output is None:
        OUTPUT.unlink(missing_ok=True)
    else:
        OUTPUT.write_bytes(previous_output)

    raise

print("\n=== EXTENDED JAVASCRIPT LOCALIZATION ===")
print("LT resource keys:", len(lt))
print("EN resource keys:", len(en))
print("Unique reusable translations:", len(dictionary))
print("Ambiguous translations excluded:", ambiguous)
print("Translation by resource key: AVAILABLE")
print("Translation by original text: AVAILABLE")
print("Parameterized text: AVAILABLE")
print("Missing translation tracking: AVAILABLE")
print("Layout registration: COMPLETE")
print("Backup: CREATED")
print("Research data: UNCHANGED")
print("Database: UNCHANGED")
print("STATUS: APPLIED")
