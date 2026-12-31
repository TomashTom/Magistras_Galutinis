import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RELEASE_OVERRIDES = {'Reproduce.ps1': {'archive_sha256': 'ecd3631f05f20bfe4e3b713a1f2868feb915e7055cebe9439d330dbab7098f0a', 'release_sha256': '85b4a4a4efaabad768f77872f313e7d599a2812a0f92c0b0f957a9ca54104a8a'}, 'docs/en/REPRODUCIBILITY_FINAL.md': {'archive_sha256': 'cfbb087cf28eaf648e8dd05f9477694ec52dc17e14357edc23dea310f0be17f0', 'release_sha256': '54e48348c9693784bf2eb5f5fe6b351fa66f2a8734f0e441c03b44c2527282dc'}, 'docs/lt/REPRODUCIBILITY_FINAL.md': {'archive_sha256': 'a642f5b097d86eaac916e39469f53b6656889f39270ec6735329e038a94c09e2', 'release_sha256': 'ab38ffad3c54d0a0fbea85fe66bb49630beccf416295e2c64de13a68c879ac50'}}

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--packages", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    manifest_path = (
        args.packages / "reproduction_support_manifest.json"
    )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8-sig")
    )

    expected = json.loads(
        (ROOT / "reproduce/reproduction_support_manifest.json")
        .read_text(encoding="utf-8-sig")
    )

    if sha256(manifest_path) != expected["manifest_sha256"]:
        raise RuntimeError("Support manifest hash mismatch")

    archive = args.packages / expected["filename"]

    if archive.stat().st_size != expected["bytes"]:
        raise RuntimeError("Support archive size mismatch")

    if sha256(archive) != expected["sha256"]:
        raise RuntimeError("Support archive hash mismatch")

    records = manifest["files"]

    if len(records) != expected["file_count"]:
        raise RuntimeError("Unexpected support file count")

    plan = []
    existing = 0

    with zipfile.ZipFile(archive) as z:

        names = [item["path"] for item in records]

        if len(set(names)) != len(names):
            raise RuntimeError("Duplicate manifest paths")

        if sorted(z.namelist()) != sorted(names):
            raise RuntimeError("Unexpected archive contents")

        for item in records:

            relative = Path(item["path"])
            target = (ROOT / relative).resolve()

            if relative.is_absolute():
                raise RuntimeError("Absolute archive path")

            if not target.is_relative_to(ROOT):
                raise RuntimeError("Unsafe archive path")

            if any(
                part.lower() in {
                    ".git", ".venv", "__pycache__",
                    "uploads", "system_runtime", "logs"
                }
                for part in relative.parts
            ):
                raise RuntimeError("Forbidden archive path")

            digest = hashlib.sha256()
            size = 0

            with z.open(item["path"]) as f:
                for chunk in iter(
                    lambda: f.read(8 * 1024**2), b""
                ):
                    digest.update(chunk)
                    size += len(chunk)

            if digest.hexdigest() != item["sha256"]:
                raise RuntimeError("Archive member hash mismatch")

            if size != item["bytes"]:
                raise RuntimeError("Archive member size mismatch")

            override = RELEASE_OVERRIDES.get(
                relative.as_posix()
            )

            if override is not None:

                if (
                    item["sha256"] != override["archive_sha256"]
                    or not target.is_file()
                    or sha256(target) != override["release_sha256"]
                ):
                    raise RuntimeError(
                        f"V7 release override integrity mismatch: {relative}"
                    )

                print("Verified newer release file:", relative)
                continue

            if target.exists():
                if sha256(target) != item["sha256"]:
                    raise RuntimeError(
                        f"Existing file differs: {relative}"
                    )
                existing += 1
            else:
                plan.append((item, target))

        installed = 0

        if not args.verify_only:

            for item, target in plan:

                target.parent.mkdir(
                    parents=True, exist_ok=True
                )

                with z.open(item["path"]) as src:
                    with target.open("xb") as dst:
                        shutil.copyfileobj(src, dst)

                if sha256(target) != item["sha256"]:
                    raise RuntimeError(
                        "Installed file hash mismatch"
                    )

                installed += 1

    print("Support files verified:", len(records))
    print("Existing identical files:", existing)
    print("Missing files before installation:", len(plan))
    print("Newly installed files:", installed)
    print("Verification only:", args.verify_only)
    print("STATUS: SUPPORT_PACKAGE_PASS")

if __name__ == "__main__":
    main()
