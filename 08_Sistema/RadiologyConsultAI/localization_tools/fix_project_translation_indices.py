from pathlib import Path

path = Path(__file__).resolve().parent / "localize_project_scientific.py"

source = path.read_text(encoding="utf-8-sig")

old = (
    '    74: "Jautrumas",\n'
    '    76: "Specifi\\u0161kumas",'
)

new = (
    '    76: "Jautrumas",\n'
    '    78: "Specifi\\u0161kumas",'
)

if source.count(old) != 1:
    raise RuntimeError("Expected index block not found")

updated = source.replace(old, new)

compile(updated, str(path), "exec")

path.write_text(updated, encoding="utf-8")

print("Control indices: CORRECTED")
print("Python syntax: PASS")
