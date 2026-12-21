import re
from pathlib import Path
from collections import Counter

APP = Path(__file__).resolve().parents[1]
WEB = APP / "RadiologyConsultAI.Web"

pattern = re.compile(
    r'TempData\s*\[|'
    r'ModelState\.AddModelError\s*\(|'
    r'BadRequest\s*\('
)

records = []
counts = Counter()

for path in sorted(
    (WEB / "Controllers").rglob("*.cs")
):

    lines = path.read_text(
        encoding="utf-8-sig"
    ).splitlines()

    in_block_comment = False

    for index, line in enumerate(lines):

        stripped = line.strip()

        if in_block_comment:
            if "*/" in stripped:
                in_block_comment = False
            continue

        if stripped.startswith("/*"):
            in_block_comment = "*/" not in stripped
            continue

        if stripped.startswith("//"):
            continue

        if not pattern.search(stripped):
            continue

        statement = [stripped]

        if not stripped.endswith(";"):

            for next_line in lines[index + 1:index + 20]:

                value = next_line.strip()

                statement.append(value)

                if value.endswith(";"):
                    break

        text = " ".join(statement)

        if text in (
            "return BadRequest();",
            "return NotFound();"
        ):
            continue

        records.append(
            f"{path.name}:{index + 1} | {text}"
        )

        counts[path.name] += 1

output = (
    APP / "localization_tools" /
    "active_controller_messages.txt"
)

output.write_text(
    "\n".join(records),
    encoding="utf-8"
)

print("\n=== ACTIVE CONTROLLER MESSAGES ===")

for name, count in sorted(counts.items()):
    print(f"{name}: {count}")

print("\nTotal active candidates:", len(records))

print("\n=== MESSAGES 1-30 ===")

for record in records[:30]:
    print(record)

print("\nSource code: UNCHANGED")
print("Database: UNCHANGED")
print("STATUS: COMPLETE")
