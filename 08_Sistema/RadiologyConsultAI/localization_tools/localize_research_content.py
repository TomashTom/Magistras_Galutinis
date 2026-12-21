import json
import re
import shutil
from pathlib import Path
from datetime import datetime
from collections import defaultdict

APP = Path(__file__).resolve().parents[1]
WEB = APP / "RadiologyConsultAI.Web"
WWW = WEB / "wwwroot"

LAYOUT = WEB / "Views" / "Shared" / "_Layout.cshtml"
OUTPUT = WWW / "js" / "research-localization.js"

lt = json.loads(
    (WWW / "localization" / "lt-LT.json")
    .read_text(encoding="utf-8-sig")
)

en = json.loads(
    (WWW / "localization" / "en-US.json")
    .read_text(encoding="utf-8-sig")
)

if set(lt) != set(en):
    raise RuntimeError("Resource mismatch")

groups = defaultdict(set)

for key, source in lt.items():

    target = en[key]

    if not isinstance(source, str):
        continue

    if not isinstance(target, str):
        continue

    if not source.strip() or source == target:
        continue

    groups[" ".join(source.split())].add(target)

dictionary = {
    source: next(iter(targets))
    for source, targets in groups.items()
    if len(targets) == 1
}

script = r"""
(function () {
    "use strict";

    const dictionary = __DICTIONARY__;

    const english = document.documentElement.lang
        .toLowerCase()
        .startsWith("en");

    if (!english) return;

    const selectors = [
        "#projectV6",
        "#researchDashboard"
    ];

    const excluded = [
        "script",
        "style",
        "textarea",
        "input",
        "select",
        "option",
        "code",
        "pre",
        "[contenteditable]",
        "[data-no-translate]"
    ].join(",");

    const translatedNodes = new WeakMap();
    const missingTexts = new Set();

    let translatedCount = 0;

    function translate(value) {

        const source = String(value);
        const normalized = source.replace(/\s+/g, " ").trim();

        if (!normalized) return source;

        if (
            Object.prototype.hasOwnProperty.call(
                dictionary, normalized
            )
        ) {
            const leading = source.match(/^\s*/)[0];
            const trailing = source.match(/\s*$/)[0];

            return leading + dictionary[normalized] + trailing;
        }

        if (/[ąčęėįšųūž]/i.test(normalized)) {
            missingTexts.add(normalized);
        }

        return source;
    }

    function translateNode(node) {

        const parent = node.parentElement;

        if (!parent || parent.closest(excluded)) {
            return;
        }

        const source = node.nodeValue;

        if (translatedNodes.get(node) === source) {
            return;
        }

        const target = translate(source);

        if (target !== source) {

            translatedNodes.set(node, target);
            node.nodeValue = target;
            translatedCount++;
        }
    }

    function translateAttributes(element) {

        if (element.closest(excluded)) return;

        for (const attribute of [
            "title",
            "aria-label",
            "alt",
            "placeholder"
        ]) {

            if (!element.hasAttribute(attribute)) {
                continue;
            }

            const source = element.getAttribute(attribute);
            const target = translate(source);

            if (source !== target) {
                element.setAttribute(attribute, target);
                translatedCount++;
            }
        }
    }

    function process(root) {

        if (root.nodeType === Node.TEXT_NODE) {
            translateNode(root);
            return;
        }

        if (root.nodeType !== Node.ELEMENT_NODE) {
            return;
        }

        if (root.closest(excluded)) return;

        translateAttributes(root);

        const walker = document.createTreeWalker(
            root,
            NodeFilter.SHOW_TEXT
        );

        while (walker.nextNode()) {
            translateNode(walker.currentNode);
        }

        root.querySelectorAll(
            "[title],[aria-label],[alt],[placeholder]"
        ).forEach(translateAttributes);
    }

    function start() {

        const roots = selectors
            .map(selector => document.querySelector(selector))
            .filter(Boolean);

        for (const root of roots) {

            process(root);

            const observer = new MutationObserver(records => {

                observer.disconnect();

                try {

                    for (const record of records) {

                        if (record.type === "characterData") {
                            translateNode(record.target);
                        }

                        if (record.type === "attributes") {
                            translateAttributes(record.target);
                        }

                        for (const node of record.addedNodes) {
                            process(node);
                        }
                    }

                } finally {

                    observer.observe(root, {
                        subtree: true,
                        childList: true,
                        characterData: true,
                        attributes: true,
                        attributeFilter: [
                            "title",
                            "aria-label",
                            "alt",
                            "placeholder"
                        ]
                    });
                }
            });

            observer.observe(root, {
                subtree: true,
                childList: true,
                characterData: true,
                attributes: true,
                attributeFilter: [
                    "title",
                    "aria-label",
                    "alt",
                    "placeholder"
                ]
            });
        }

        window.RCResearchLocalization = Object.freeze({

            dictionarySize: Object.keys(dictionary).length,

            get translatedCount() {
                return translatedCount;
            },

            get missingTexts() {
                return Array.from(missingTexts).sort();
            }

        });
    }

    if (document.readyState === "loading") {
        document.addEventListener(
            "DOMContentLoaded",
            start,
            { once: true }
        );
    } else {
        start();
    }

})();
"""

script = script.replace(
    "__DICTIONARY__",
    json.dumps(dictionary, ensure_ascii=False, indent=2)
)

content = LAYOUT.read_bytes().decode("utf-8-sig")

pattern = re.compile(
    r'<script\b[^>]*src="[^"]*/js/localization-extended\.js"'
    r'[^>]*>\s*</script>',
    re.IGNORECASE
)

matches = list(pattern.finditer(content))

if len(matches) != 1:
    raise RuntimeError(
        f"Expected one extension registration, found {len(matches)}"
    )

updated = content

if "research-localization.js" not in content:

    match = matches[0]

    tag = (
        '\n    <script '
        'src="~/js/research-localization.js" '
        'asp-append-version="true" defer></script>'
    )

    updated = (
        content[:match.end()] +
        tag +
        content[match.end():]
    )

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

backup = (
    APP / "localization_tools" /
    "backups" / f"research_localization_{stamp}"
)

original = {}

for path in [LAYOUT, OUTPUT]:

    if path.exists():

        original[path] = path.read_bytes()

        destination = backup / path.relative_to(APP)
        destination.parent.mkdir(parents=True, exist_ok=True)

        shutil.copy2(path, destination)

try:

    OUTPUT.write_text(script, encoding="utf-8")
    LAYOUT.write_bytes(updated.encode("utf-8"))

except Exception:

    for path in [LAYOUT, OUTPUT]:

        if path in original:
            path.write_bytes(original[path])
        else:
            path.unlink(missing_ok=True)

    raise

print("\n=== RESEARCH CONTENT LOCALIZATION ===")
print("Reusable translations:", len(dictionary))
print("Project page: INCLUDED")
print("Research dashboard: INCLUDED")
print("Dynamic HTML: SUPPORTED")
print("SVG text: SUPPORTED")
print("Dynamic content monitoring: ENABLED")
print("Missing translation tracking: ENABLED")
print("Lithuanian mode: UNCHANGED")
print("Research JSON: UNCHANGED")
print("Model identifiers: NOT REWRITTEN")
print("Database: UNCHANGED")
print("Backups:", backup)
print("STATUS: APPLIED")
