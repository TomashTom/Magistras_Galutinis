from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "reproduce/v7_method_artifacts"

manifest = json.loads(
    (PACKAGE / "manifest.json").read_text(encoding="utf-8-sig")
)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

for item in manifest["records"]:
    source = (PACKAGE / item["package_file"]).resolve()
    target = (ROOT / item["original_file"]).resolve()

    assert source.is_relative_to(PACKAGE.resolve())
    assert target.is_relative_to(ROOT.resolve())
    assert sha(source) == item["sha256"]

    if target.exists():
        assert sha(target) == item["sha256"], target
        continue

    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)

    assert sha(target) == item["sha256"]

print("V7 METHOD ARTIFACT RESTORATION: PASS")
