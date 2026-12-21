import argparse
import hashlib
import json
import re
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "reproduce/model_packages.json"

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()

def verify(path, package):
    if path.stat().st_size != int(package["bytes"]):
        raise RuntimeError(f"Size mismatch: {path.name}")
    if sha256(path) != package["sha256"]:
        raise RuntimeError(f"SHA256 mismatch: {path.name}")

def main():
    parser = argparse.ArgumentParser(
        description="Prepare verified Full Fusion V6 model packages"
    )

    parser.add_argument(
        "--group",
        choices=["SYSTEM", "ALL"],
        default="SYSTEM"
    )

    parser.add_argument(
        "--local-packages",
        type=Path,
        default=ROOT / "results/zenodo_packages"
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    config = json.loads(CONFIG.read_text(encoding="utf-8"))

    selected = [
        p for p in config["packages"]
        if args.group == "ALL" or p["group"] == "SYSTEM"
    ]

    expected_groups = (
        {"SYSTEM", "RESEARCH_EXTRA"}
        if args.group == "ALL"
        else {"SYSTEM"}
    )

    if {p["group"] for p in selected} != expected_groups:
        raise RuntimeError("Incomplete package configuration")

    output = args.output.resolve()

    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}"
        )

    output.parent.mkdir(parents=True, exist_ok=True)

    required = sum(int(p["bytes"]) for p in selected) * 2

    if shutil.disk_usage(output.parent).free < required:
        raise RuntimeError("Insufficient free disk space")

    for package in selected:
        local = args.local_packages / package["filename"]
        if not local.is_file():
            if not package.get("download_url"):
                raise RuntimeError(
                    f"No local package or download URL: {local.name}"
                )

    with tempfile.TemporaryDirectory(
        prefix="model_packages_",
        dir=output.parent
    ) as temporary:

        temp = Path(temporary)
        extracted = temp / "extracted"
        extracted.mkdir()

        total_weights = 0

        for package in selected:

            name = package["filename"]
            group = package["group"]
            archive_path = args.local_packages / name

            print(f"\nPackage: {name}", flush=True)

            if archive_path.is_file():
                print("Source: LOCAL")
            else:
                print("Source: REMOTE")
                archive_path = temp / name

                with urllib.request.urlopen(
                    package["download_url"], timeout=120
                ) as response:
                    with archive_path.open("wb") as target:
                        shutil.copyfileobj(
                            response, target, 8 * 1024**2
                        )

            verify(archive_path, package)
            print("Archive SHA256: PASS")

            with zipfile.ZipFile(archive_path) as archive:

                members = archive.infolist()

                if len(members) != package["weight_count"]:
                    raise RuntimeError("Unexpected weight count")

                names = [m.filename for m in members]

                if len(names) != len(set(names)):
                    raise RuntimeError("Duplicate archive members")

                group_dir = extracted / group
                group_dir.mkdir()

                for member in members:

                    pattern = (
                        re.escape(group)
                        + r"/([a-f0-9]{64})\.weight"
                    )

                    match = re.fullmatch(pattern, member.filename)

                    if not match:
                        raise RuntimeError(
                            f"Unexpected member: {member.filename}"
                        )

                    expected_hash = match.group(1)
                    target = group_dir / f"{expected_hash}.weight"

                    with archive.open(member) as src:
                        with target.open("xb") as dst:
                            shutil.copyfileobj(
                                src, dst, 8 * 1024**2
                            )

                    if sha256(target) != expected_hash:
                        raise RuntimeError(
                            f"Weight SHA256 mismatch: {target.name}"
                        )

                    total_weights += 1

            print("Extracted weights:", len(members))
            print("Individual weight verification: PASS")

        report = {
            "status": "PASS",
            "group": args.group,
            "verified_weights": total_weights,
            "live_system_installation_performed": False
        }

        (extracted / "package_verification.json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8"
        )

        extracted.rename(output)

    print("\nTotal verified weights:", total_weights)
    print("Output:", output)
    print("STATUS: MODEL_PACKAGES_READY")

if __name__ == "__main__":
    main()
