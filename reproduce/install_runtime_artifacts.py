import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FUSION = ROOT / "08_Sistema/RadiologyConsultAI/ai-service/fusion_v6"

def sha256(data):
    return hashlib.sha256(data).hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--packages", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(
        (ROOT / "reproduce/runtime_artifacts.json")
        .read_text(encoding="utf-8-sig")
    )

    archive = args.packages / manifest["filename"]

    if not archive.is_file():
        raise FileNotFoundError(archive)

    if archive.stat().st_size != manifest["bytes"]:
        raise RuntimeError("Runtime archive size mismatch")

    if sha256(archive.read_bytes()) != manifest["sha256"]:
        raise RuntimeError("Runtime archive hash mismatch")

    plan = []

    with zipfile.ZipFile(archive) as z:
        expected = [r["path"] for r in manifest["artifacts"]]

        if sorted(z.namelist()) != sorted(expected):
            raise RuntimeError("Unexpected archive contents")

        for record in manifest["artifacts"]:
            target = (FUSION / record["path"]).resolve()

            if not target.is_relative_to(FUSION.resolve()):
                raise RuntimeError("Unsafe artifact path")

            data = z.read(record["path"])

            if len(data) != record["bytes"]:
                raise RuntimeError("Artifact size mismatch")

            if sha256(data) != record["sha256"]:
                raise RuntimeError("Artifact hash mismatch")

            if target.exists():
                if sha256(target.read_bytes()) != record["sha256"]:
                    raise RuntimeError(f"Existing artifact differs: {target}")

            plan.append((target, data, record["sha256"]))

    installed = 0

    for target, data, digest in plan:
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)

            with target.open("xb") as f:
                f.write(data)

            installed += 1

        if sha256(target.read_bytes()) != digest:
            raise RuntimeError("Installed artifact hash mismatch")

    print("New runtime artifacts:", installed)
    print("Verified runtime artifacts:", len(plan))
    print("STATUS: RUNTIME_ARTIFACT_INSTALLATION_PASS")

if __name__ == "__main__":
    main()
