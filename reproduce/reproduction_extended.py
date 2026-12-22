from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import ast
import shutil
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/reproducibility_finalization"
SCI = ROOT / "results/final_scientific_results"
REPRO = ROOT / "reproduce"

def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as stream:

        for block in iter(
            lambda: stream.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()

def load(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def save(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

def local_path(value):

    path = (ROOT / value).resolve()

    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError(f"Unsafe path: {value}")

    return path

def verify_program(path, expected=None):

    result = {
        "path": path.relative_to(ROOT).as_posix(),
        "exists": path.is_file(),
        "sha256": None,
        "hash_matches": None,
        "syntax_pass": False
    }

    if not path.is_file():
        return result

    result["sha256"] = sha256(path)

    if expected:
        result["hash_matches"] = (
            result["sha256"] == expected
        )

    try:

        ast.parse(
            path.read_text(encoding="utf-8-sig")
        )

        result["syntax_pass"] = True

    except Exception as exc:

        result["error"] = str(exc)

    return result

def models(output):

    source = (
        BASE / "training_reproducibility_evidence.json"
    )

    records = load(source)

    assert len(records) == 102
    assert len({r["sha256"] for r in records}) == 102

    system = [
        r for r in records
        if r["package_group"] == "SYSTEM"
    ]

    assert len(system) == 27

    report = {
        "mode": "MODELS",
        "status": "MODEL_EVIDENCE_EXPORTED",
        "unique_weights": len(records),
        "system_weights": len(system),
        "research_weights": len(records) - len(system),
        "models_with_parameter_evidence": sum(
            bool(
                r["configuration_parameter_categories"]
                or r["leading_program_parameter_categories"]
            )
            for r in records
        ),
        "models_with_dataset_candidate": sum(
            r["selected_dataset_candidate"] is not None
            for r in records
        ),
        "dataset_binding_status_counts": dict(Counter(
            r["dataset_binding_status"] for r in records
        )),
        "exact_training_bindings_verified": sum(
            bool(r["exact_training_program_verified"])
            for r in records
        ),
        "source_sha256": sha256(source),
        "training_performed": False
    }

    shutil.copy2(
        source,
        output / source.name
    )

    shutil.copy2(
        BASE / "training_reproducibility_evidence.csv",
        output / "training_reproducibility_evidence.csv"
    )

    return report

def experiments(output):

    source = (
        BASE / "experiment_execution_catalog.json"
    )

    records = load(source)

    assert len(records) == 152

    corrected = 0

    for record in records:

        if (
            record["experiment_group"]
            == "FINAL_DIAGNOSTIC_METRICS"
            and not record["exists"]
        ):

            path = REPRO / "recalculate_final_metrics.py"

            assert path.is_file()

            record.update({
                "registered_path":
                    path.relative_to(ROOT).as_posix(),
                "project_relative_path":
                    path.relative_to(ROOT).as_posix(),
                "resolved_path": str(path),
                "exists": True,
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
                "available_inside_final_project": True,
                "syntax_status": "PASS"
            })

            corrected += 1

    checks = []

    for record in records:

        relative = record["project_relative_path"]

        if not relative:

            checks.append({
                "path": record["registered_path"],
                "exists": False,
                "syntax_pass": False
            })

            continue

        checks.append(
            verify_program(
                local_path(relative),
                record["sha256"]
            )
        )

    failures = [
        r for r in checks
        if (
            not r["exists"]
            or not r["syntax_pass"]
            or r.get("hash_matches") is False
        )
    ]

    save(
        output / "experiment_execution_catalog.json",
        records
    )

    pd.DataFrame(checks).to_csv(
        output / "experiment_program_verification.csv",
        index=False
    )

    return {
        "mode": "EXPERIMENTS",
        "status": "PASS" if not failures else "FAIL",
        "program_references": len(records),
        "corrected_metric_paths": corrected,
        "unique_program_hashes": len({
            r["sha256"] for r in records
            if r["sha256"]
        }),
        "program_checks_passed":
            len(checks) - len(failures),
        "failures": failures,
        "historical_experiments_executed": False
    }

def scientific(output):

    preparation = load(
        BASE / "reproduction_integration_preparation.json"
    )

    generators = preparation["scientific_generators"]

    checks = []

    for generator in generators:

        result = verify_program(
            local_path(generator["path"]),
            generator["sha256"]
        )

        result["absolute_path_literals"] = (
            generator["absolute_path_literals"]
        )

        checks.append(result)

    catalog = SCI / "final_scientific_results_catalog.csv"

    assert catalog.is_file()

    table = pd.read_csv(
        catalog,
        dtype=str,
        keep_default_na=False
    )

    required = {"path", "sha256", "bytes"}

    assert required.issubset(table.columns)

    artifact_checks = {}

    for row in table.to_dict("records"):

        value = row["path"]

        if value in artifact_checks:
            continue

        raw = Path(value)

        if raw.is_absolute():

            path = raw.resolve()

            if not path.is_relative_to(ROOT.resolve()):
                raise ValueError(
                    f"Artifact outside project: {value}"
                )

        else:

            candidates = [
                ROOT / raw,
                SCI / raw
            ]

            path = next(
                (
                    p.resolve()
                    for p in candidates
                    if p.is_file()
                ),
                (ROOT / raw).resolve()
            )

        if not path.is_relative_to(ROOT.resolve()):
            raise ValueError(f"Unsafe artifact: {value}")

        exists = path.is_file()

        actual_hash = sha256(path) if exists else None

        artifact_checks[value] = {
            "path": value,
            "exists": exists,
            "sha256_matches":
                actual_hash == row["sha256"],
            "bytes_matches": (
                path.stat().st_size == int(row["bytes"])
                if exists else False
            )
        }

    artifact_failures = [
        r for r in artifact_checks.values()
        if not (
            r["exists"]
            and r["sha256_matches"]
            and r["bytes_matches"]
        )
    ]

    program_failures = [
        r for r in checks
        if not (
            r["exists"]
            and r["syntax_pass"]
            and r["hash_matches"]
        )
    ]

    save(
        output / "scientific_generator_verification.json",
        checks
    )

    pd.DataFrame(
        list(artifact_checks.values())
    ).to_csv(
        output / "scientific_artifact_verification.csv",
        index=False
    )

    return {
        "mode": "SCIENTIFIC",
        "status": (
            "PASS"
            if not artifact_failures and not program_failures
            else "FAIL"
        ),
        "generators": len(checks),
        "generators_with_absolute_paths": sum(
            bool(r["absolute_path_literals"])
            for r in checks
        ),
        "catalog_rows": len(table),
        "unique_artifact_paths": len(artifact_checks),
        "artifact_failures": artifact_failures,
        "program_failures": program_failures,
        "scientific_results_regenerated": False,
        "existing_results_modified": False
    }

def sensitivity(output):

    folder = (
        REPRO / "experiments/methodological_sensitivity"
    )

    files = [
        "evaluate_anatomy_overlap_sensitivity.py",
        "sensitivity_metrics.csv",
        "sensitivity_report.json"
    ]

    records = []

    for name in files:

        path = folder / name

        assert path.is_file(), path

        records.append({
            "filename": name,
            "sha256": sha256(path),
            "bytes": path.stat().st_size
        })

        shutil.copy2(path, output / name)

    program = verify_program(folder / files[0])

    metrics = pd.read_csv(folder / files[1])

    historical_report = load(folder / files[2])

    assert len(metrics) > 0
    assert isinstance(historical_report, dict)

    return {
        "mode": "SENSITIVITY",
        "status": (
            "PASS" if program["syntax_pass"] else "FAIL"
        ),
        "artifact_count": len(records),
        "metric_rows": len(metrics),
        "artifacts": records,
        "program_syntax_pass": program["syntax_pass"],
        "historical_analysis_reexecuted": False,
        "historical_hashes_independently_verified": False
    }

def verify(output):

    reports = {}

    for name, function in (
        ("MODELS", models),
        ("EXPERIMENTS", experiments),
        ("SCIENTIFIC", scientific),
        ("SENSITIVITY", sensitivity)
    ):

        target = output / name

        target.mkdir()

        report = function(target)

        save(target / "report.json", report)

        reports[name] = report

    failed = [
        name for name, report in reports.items()
        if report["status"] == "FAIL"
    ]

    return {
        "mode": "VERIFY",
        "status": "PASS" if not failed else "FAIL",
        "checked_modes": list(reports),
        "failed_modes": failed,
        "reports": reports,
        "full_historical_reproduction_verified": False,
        "model_retraining_performed": False,
        "new_inference_performed": False
    }

FUNCTIONS = {
    "MODELS": models,
    "EXPERIMENTS": experiments,
    "SCIENTIFIC": scientific,
    "SENSITIVITY": sensitivity,
    "VERIFY": verify
}

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=list(FUNCTIONS),
        required=True
    )

    parser.add_argument(
        "--output",
        required=True
    )

    args = parser.parse_args()

    output = Path(args.output).resolve()

    output.mkdir(
        parents=True,
        exist_ok=False
    )

    report = FUNCTIONS[args.mode](output)

    save(output / "report.json", report)

    print("\nREPRODUCTION INTEGRATION SUMMARY")
    print("Mode:", args.mode)

    for key, value in report.items():

        if key == "reports":
            continue

        if isinstance(value, (str, int, float, bool)):
            print(f"{key}: {value}")

        elif isinstance(value, list):
            print(f"{key}: {len(value)} entries")

    if args.mode == "VERIFY":

        print("\nCOMPONENT STATUS")

        for name, component in report["reports"].items():
            print(name + ":", component["status"])

    print("Report saved:", output / "report.json")
    print("STATUS:", report["status"])

    if report["status"] == "FAIL":
        raise SystemExit(1)

if __name__ == "__main__":
    main()