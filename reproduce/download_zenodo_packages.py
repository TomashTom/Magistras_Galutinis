import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "reproduce/zenodo_download_catalog.json"

GROUPS = {
    "SYSTEM": {
        "SYSTEM.zip",
        "RUNTIME_EXTRA.zip",
        "REPRODUCTION_SUPPORT.zip"
    },
    "ALL": {
        "SYSTEM.zip",
        "RESEARCH_EXTRA.zip",
        "RUNTIME_EXTRA.zip",
        "REPRODUCTION_SUPPORT.zip"
    },
    "DATASETS": {
        "DATASETS_TRAINING.zip",
        "DATASETS_TEST.zip",
        "ANNOTATIONS.zip"
    },
    "SCIENTIFIC": {
        "SCIENTIFIC_RESULTS.zip"
    }
}

def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(8 * 1024**2), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()

def verify(path, record):
    if path.stat().st_size != record["bytes"]:
        raise RuntimeError(f"Size mismatch: {path.name}")

    if sha256(path) != record["sha256"]:
        raise RuntimeError(f"SHA256 mismatch: {path.name}")

def download(record, destination):
    name = record["filename"]
    target = destination / name

    if target.is_file():
        verify(target, record)
        print(f"{name}: LOCAL | SHA256 PASS", flush=True)
        return

    if shutil.disk_usage(destination).free < record["bytes"]:
        raise RuntimeError(f"Insufficient disk space: {name}")

    print(f"{name}: DOWNLOADING", flush=True)

    fd, temporary = tempfile.mkstemp(
        prefix=name + ".",
        suffix=".part",
        dir=destination
    )

    os.close(fd)
    partial = Path(temporary)

    try:
        request = urllib.request.Request(
            record["download_url"],
            headers={
                "User-Agent": "RadiologyConsultAI/1.0"
            }
        )

        received = 0
        last_percent = -10

        with urllib.request.urlopen(
            request, timeout=120
        ) as response, partial.open("wb") as stream:

            while chunk := response.read(8 * 1024**2):

                received += len(chunk)

                if received > record["bytes"]:
                    raise RuntimeError(
                        f"Unexpected download size: {name}"
                    )

                stream.write(chunk)

                percent = int(
                    received * 100 / record["bytes"]
                )

                if percent >= last_percent + 10:
                    print(f"  {percent}%", flush=True)
                    last_percent = percent

        verify(partial, record)

        if target.exists():
            raise FileExistsError(target)

        partial.rename(target)

        print(
            f"{name}: DOWNLOADED | SHA256 PASS",
            flush=True
        )

    finally:
        partial.unlink(missing_ok=True)

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--group",
        choices=[*GROUPS, "COMPLETE"],
        default="SYSTEM"
    )

    parser.add_argument(
        "--packages",
        type=Path,
        default=ROOT / "results/zenodo_packages"
    )

    parser.add_argument(
        "--plan-only",
        action="store_true"
    )

    args = parser.parse_args()

    catalog = json.loads(
        CATALOG.read_text(encoding="utf-8")
    )

    records = {
        record["filename"]: record
        for record in catalog["files"]
    }

    selected = (
        set(records)
        if args.group == "COMPLETE"
        else GROUPS[args.group]
    )

    assert selected <= set(records)

    destination = args.packages.resolve()

    print("Group:", args.group)
    print("Destination:", destination)

    missing_bytes = 0

    for name in sorted(selected):
        record = records[name]

        assert Path(name).name == name

        expected_url = (
            "https://zenodo.org/api/records/"
            + str(catalog["record_id"])
            + "/files/" + name + "/content"
        )

        assert record["download_url"] == expected_url

        exists = (destination / name).is_file()

        if not exists:
            missing_bytes += record["bytes"]

        if args.plan_only:
            print(
                name,
                "LOCAL" if exists else "REMOTE",
                record["bytes"]
            )

    print("Selected packages:", len(selected))
    print("Missing download bytes:", missing_bytes)

    if args.plan_only:
        print("STATUS: DOWNLOAD_PLAN_READY")
        return

    destination.mkdir(parents=True, exist_ok=True)

    if shutil.disk_usage(destination).free < missing_bytes:
        raise RuntimeError("Insufficient download space")

    for name in sorted(selected):
        download(records[name], destination)

    print("STATUS: ZENODO_PACKAGES_READY")

if __name__ == "__main__":
    main()
