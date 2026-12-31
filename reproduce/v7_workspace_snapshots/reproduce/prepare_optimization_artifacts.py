import argparse
import csv
import hashlib
import json
import shutil
import tempfile
import time

from pathlib import Path
from collections import Counter

REGISTRY = (
    Path(__file__).resolve().parent
    / "datasets"
    / "fusion_optimization_artifact_registry.csv"
)

COMPONENTS = [
    "CLASSIFIER_MIX",
    "DETECTOR_MIX",
    "ANATOMY_MIX",
    "GRADCAM_MIX",
    "ZONE_FUSION"
]


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)

    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def safe_path(base, relative):

    base = base.resolve()
    relative = Path(relative)

    require(
        not relative.is_absolute()
        and ".." not in relative.parts,
        f"Unsafe path: {relative}"
    )

    path = (base / relative).resolve()

    require(
        path.is_relative_to(base),
        f"Path outside root: {path}"
    )

    return path


def main():

    parser = argparse.ArgumentParser(
        description="Restore registered Fusion V6 optimization artifacts."
    )

    parser.add_argument(
        "--component",
        choices=["ALL", *COMPONENTS],
        default="ALL"
    )

    parser.add_argument(
        "--source-root",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--include-caches",
        action="store_true"
    )

    parser.add_argument(
        "--verify-only",
        action="store_true"
    )

    args = parser.parse_args()

    source = args.source_root.resolve()
    output = args.output.resolve()

    require(source.is_dir(), "Source root missing.")
    require(not output.exists(), "Output already exists.")
    require(
        not source.is_relative_to(output),
        "Output contains source root."
    )

    with REGISTRY.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        registry = list(csv.DictReader(f))

    selected = []
    skipped_caches = 0

    for row in registry:

        components = row["components"].split(";")
        roles = row["roles"].split(";")

        if (
            args.component != "ALL"
            and args.component not in components
        ):
            continue

        if (
            not args.include_caches
            and "CACHE_CANDIDATE" in roles
        ):
            skipped_caches += 1
            continue

        selected.append(row)

    require(bool(selected), "No selected artifacts.")

    paths = [r["relative_path"] for r in selected]

    require(
        len(paths) == len(set(paths)),
        "Duplicate registry paths."
    )

    print("Selected artifacts:", len(selected))
    print("Skipped cache artifacts:", skipped_caches)

    expected_bytes = sum(
        int(row["bytes"]) for row in selected
    )

    print(
        f"Expected size: "
        f"{expected_bytes / 1024**3:.3f} GiB"
    )

    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    work = Path(tempfile.mkdtemp(
        prefix=".optimization_restore_",
        dir=output.parent
    ))

    counts = Counter()
    verified = 0
    restored = 0
    started = time.perf_counter()

    try:

        for row in selected:

            relative = row["relative_path"]
            original = safe_path(source, relative)

            require(
                original.is_file(),
                f"Missing artifact: {relative}"
            )

            require(
                original.stat().st_size == int(row["bytes"]),
                f"Source size mismatch: {relative}"
            )

            require(
                sha256(original) == row["sha256"],
                f"Source SHA256 mismatch: {relative}"
            )

            verified += 1

            if not args.verify_only:

                target = safe_path(
                    work / "artifacts",
                    relative
                )

                target.parent.mkdir(
                    parents=True, exist_ok=True
                )

                shutil.copyfile(original, target)

                require(
                    target.stat().st_size == int(row["bytes"]),
                    f"Output size mismatch: {relative}"
                )

                require(
                    sha256(target) == row["sha256"],
                    f"Output SHA256 mismatch: {relative}"
                )

                restored += 1

            for component in row["components"].split(";"):
                counts[component] += 1

        if not args.verify_only:

            actual = {
                p.relative_to(
                    work / "artifacts"
                ).as_posix()
                for p in (work / "artifacts").rglob("*")
                if p.is_file()
            }

            require(
                actual == set(paths),
                "Restored artifact membership mismatch."
            )

        with (work / "selected_artifacts.csv").open(
            "x",
            encoding="utf-8",
            newline=""
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(selected[0])
            )

            writer.writeheader()
            writer.writerows(selected)

        report = {
            "status": "PASS",
            "component": args.component,
            "include_caches": args.include_caches,
            "verify_only": args.verify_only,
            "selected_artifacts": len(selected),
            "verified_source_artifacts": verified,
            "restored_artifacts": restored,
            "skipped_cache_artifacts": skipped_caches,
            "selected_bytes": expected_bytes,
            "component_counts": dict(counts),
            "elapsed_seconds": time.perf_counter() - started,
            "scope": "REGISTERED_ARTIFACT_BYTE_RECONSTRUCTION",
            "registry_sha256": sha256(REGISTRY),
            "all_runtime_dependencies_verified": False,
            "original_path_rebinding_performed": False,
            "optimization_reproduction_tested": False,
            "redistribution_rights_verified": False,
            "original_sources_modified": False
        }

        (work / "reconstruction_report.json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8"
        )

        work.rename(output)

    except BaseException:

        if work.exists():
            shutil.rmtree(work)

        raise

    for component in COMPONENTS:

        if counts[component]:
            print(
                f"{component}: "
                f"{counts[component]} artifacts"
            )

    print("Verified source artifacts:", verified)
    print("Restored artifacts:", restored)
    print("SHA256 verification: PASS")
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
