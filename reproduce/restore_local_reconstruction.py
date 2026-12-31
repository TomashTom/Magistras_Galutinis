from pathlib import Path
import hashlib
import zipfile
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]

assert len(sys.argv) == 2, "Provide the authorized local ZIP archive"

with zipfile.ZipFile(sys.argv[1]) as z:
    manifest = json.loads(
        z.read("_reconstruction_manifest.json")
    )

    for item in manifest["files"]:

        target = (ROOT / item["path"]).resolve()

        assert target.is_relative_to(ROOT.resolve())
        assert ".git" not in target.relative_to(ROOT).parts

        if target.exists():
            with target.open("rb") as f:
                actual = hashlib.file_digest(f, "sha256").hexdigest()

            assert actual == item["sha256"], (
                "Existing file differs", target
            )
            continue

        target.parent.mkdir(parents=True, exist_ok=True)

        tmp = target.with_name(target.name + ".restore_tmp")

        assert not tmp.exists()

        try:
            with z.open(item["path"]) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst)

            with tmp.open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == item["sha256"]

            assert not target.exists()
            tmp.replace(target)

        finally:
            if tmp.exists():
                tmp.unlink()

print("LOCAL RECONSTRUCTION RESTORED: PASS")
