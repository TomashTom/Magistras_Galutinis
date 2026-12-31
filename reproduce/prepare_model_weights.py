import argparse
import csv
import hashlib
import shutil
import json
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "reproduce/models/weight_registry.csv"

def sha256_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(chunk)

    return h.hexdigest()

def safe_path(root, relative):
    root = root.resolve()
    target = (root / relative).resolve()

    if not target.is_relative_to(root):
        raise RuntimeError(f"Unsafe path: {relative}")

    return target

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--group",
        choices=["ALL", "SYSTEM", "RESEARCH"],
        default="SYSTEM"
    )

    parser.add_argument(
        "--package",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--verify-only",
        action="store_true"
    )

    args = parser.parse_args()

    with REGISTRY.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    if args.group == "SYSTEM":
        rows = [
            r for r in rows
            if r["distribution_group"] == "SYSTEM_RUNTIME_CANDIDATE"
        ]

    elif args.group == "RESEARCH":
        rows = [
            r for r in rows
            if r["distribution_group"] == "RESEARCH_BEST_CANDIDATE"
        ]

    verified = {}

    for row in rows:
        digest = row["sha256"]

        if digest in verified:
            continue

        candidates = [
            safe_path(args.package, row["package_relative_path"]),
            safe_path(args.package, "SYSTEM/" + row["package_relative_path"]),
            safe_path(args.package, "RESEARCH_EXTRA/" + row["package_relative_path"])
        ]

        existing = [p for p in candidates if p.is_file()]

        if not existing:
            raise FileNotFoundError(
                f"Weight not found: {row['sha256']}"
            )

        if len(existing) != 1:
            raise RuntimeError(
                f"Ambiguous package weight: {row['sha256']}"
            )

        source = existing[0]

        if not source.is_file():
            raise FileNotFoundError(source)

        if source.stat().st_size != int(row["bytes"]):
            raise RuntimeError(f"Size mismatch: {source}")

        if sha256_file(source) != digest:
            raise RuntimeError(f"SHA256 mismatch: {source}")

        verified[digest] = source

    print("Verified unique package files:", len(verified))

    if args.verify_only:
        print("STATUS: PACKAGE_VERIFIED")
        return

    output = args.output.resolve()

    if output.exists():
        raise RuntimeError("Output directory already exists.")

    output.parent.mkdir(parents=True, exist_ok=True)

    temp = Path(tempfile.mkdtemp(
        prefix=output.name + "_temporary_",
        dir=output.parent
    ))

    try:
        for row in rows:

            source = verified[row["sha256"]]

            target = safe_path(
                temp,
                row["relative_path"]
            )

            target.parent.mkdir(
                parents=True, exist_ok=True
            )

            shutil.copy2(source, target)

            if sha256_file(target) != row["sha256"]:
                raise RuntimeError(
                    f"Restored file mismatch: {target}"
                )

        report = {
            "status": "PASS",
            "group": args.group,
            "restored_weight_references": len(rows),
            "verified_unique_weights": len(verified),
            "sha256_verified": True,
            "model_inference_verified": False
        }

        (temp / "weight_reconstruction_report.json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8"
        )

        temp.rename(output)

    except Exception:
        shutil.rmtree(temp, ignore_errors=True)
        raise

    print("Restored weight references:", len(rows))
    print("STATUS: WEIGHT_RECONSTRUCTION_PASS")

if __name__ == "__main__":
    main()
