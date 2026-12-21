import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "08_Sistema/RadiologyConsultAI"

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restored", type=Path, required=True)
    args = parser.parse_args()

    restored = args.restored.resolve()

    if not restored.is_dir():
        raise FileNotFoundError(restored)

    if not APP.is_dir():
        raise FileNotFoundError(APP)

    plan = []
    targets = set()

    for source in sorted(restored.rglob("*")):
        if not source.is_file():
            continue

        if source.suffix.lower() not in {".pt", ".pth", ".ckpt"}:
            continue

        parts = source.relative_to(restored).parts

        if "08_Sistema" not in parts:
            continue

        target = ROOT.joinpath(
            *parts[parts.index("08_Sistema"):]
        ).resolve()

        if not target.is_relative_to(APP.resolve()):
            raise RuntimeError(f"Unsafe target: {target}")

        if target in targets:
            raise RuntimeError(f"Duplicate target: {target}")

        targets.add(target)
        digest = sha256(source)

        if target.exists() and sha256(target) != digest:
            raise RuntimeError(f"Existing weight differs: {target}")

        plan.append((source, target, digest))

    if len(plan) != 27:
        raise RuntimeError(f"Expected 27 system weights, found {len(plan)}")

    required = sum(
        src.stat().st_size
        for src, dst, _ in plan
        if not dst.exists()
    )

    if shutil.disk_usage(ROOT).free < required:
        raise RuntimeError("Insufficient disk space")

    installed = 0
    existing = 0

    for source, target, digest in plan:
        if target.exists():
            existing += 1
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".partial")

            if temporary.exists():
                raise FileExistsError(temporary)

            try:
                shutil.copy2(source, temporary)

                if sha256(temporary) != digest:
                    raise RuntimeError("Copy verification failed")

                temporary.rename(target)
                installed += 1
            finally:
                if temporary.exists():
                    temporary.unlink()

        if sha256(target) != digest:
            raise RuntimeError(f"Installed hash mismatch: {target}")

    report = {
        "status": "PASS",
        "verified_weights": len(plan),
        "newly_installed": installed,
        "already_present": existing,
        "runtime_inference_verified": False
    }

    (restored.parent / "installation_summary.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("Newly installed:", installed)
    print("Already present:", existing)
    print("Verified system weights:", len(plan))
    print("STATUS: SYSTEM_INSTALLATION_PASS")

if __name__ == "__main__":
    main()
