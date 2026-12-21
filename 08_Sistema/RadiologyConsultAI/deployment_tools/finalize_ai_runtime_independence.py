import json
import hashlib

from pathlib import Path
from datetime import datetime

APP = Path.cwd().resolve()
TOOLS = APP / "deployment_tools"

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)


print("=" * 65)
print("11.93.9.5.6 - FINAL AI INDEPENDENCE VERIFICATION")
print("=" * 65)

print("\n[1] EVIDENCE VERIFICATION")

expected_reports = {
    "python_runtime_installation.json": "PASS",
    "python_functional_verification.json": "PASS",
    "local_venv_fusion_regression.json": "PASS",
    "independent_python_final_verification.json": "PASS",
    "external_dependency_inventory.json": "INVENTORY_COMPLETE",
    "external_reference_analysis.json": "ANALYSIS_COMPLETE",
    "remaining_reference_review.json": "REVIEW_COMPLETE",
    "independence_guard_control_verification.json": "PASS",
    "guarded_shutdown_fix_verification.json": "PASS",
    "fastapi_guarded_health_verification.json": "PASS",
    "fastapi_guarded_regression_verification.json": "PASS",
    "fastapi_guarded_final_access_verification.json": "PASS"
}

reports = {}
evidence_hashes = {}

for name, expected in expected_reports.items():

    path = TOOLS / name
    report = read_json(path)

    require(
        report["status"] == expected,
        f"Invalid evidence status: {name}"
    )

    reports[name] = report
    evidence_hashes[name] = sha256(path)

print(
    f"Evidence reports: "
    f"{len(reports)}/{len(expected_reports)} PASS"
)

python_report = reports[
    "independent_python_final_verification.json"
]

control = reports[
    "independence_guard_control_verification.json"
]

fix = reports[
    "guarded_shutdown_fix_verification.json"
]

health = reports[
    "fastapi_guarded_health_verification.json"
]

regression = reports[
    "fastapi_guarded_regression_verification.json"
]

final = reports[
    "fastapi_guarded_final_access_verification.json"
]

session_path = TOOLS / "fastapi_guarded_session.json"
audit_path = TOOLS / "fastapi_guarded_access_report.json"

session = read_json(session_path)
audit = read_json(audit_path)

print("\n[2] EVIDENCE CHAIN INTEGRITY")

linked_files = {
    "session_sha256": session_path,
    "access_audit_sha256": audit_path,
    "health_report_sha256":
        TOOLS / "fastapi_guarded_health_verification.json",
    "regression_report_sha256":
        TOOLS / "fastapi_guarded_regression_verification.json",
    "guard_sha256":
        TOOLS / "runtime_independence_guard.py",
    "launcher_sha256":
        TOOLS / "start_fastapi_guarded_test.py",
    "regression_script_sha256":
        TOOLS / "test_fastapi_standalone_regression.py",
    "regression_summary_sha256":
        TOOLS / "fastapi_regression_results/regression_summary.json"
}

for key, path in linked_files.items():

    require(
        sha256(path).lower() == final[key].lower(),
        f"Evidence integrity mismatch: {path.name}"
    )

print(
    f"Linked evidence hashes: "
    f"{len(linked_files)}/{len(linked_files)} PASS"
)

require(
    control["guard_sha256"].lower()
    == final["guard_sha256"].lower(),
    "Guard differs from control-tested version."
)

require(
    fix["new_launcher_sha256"].lower()
    == final["launcher_sha256"].lower(),
    "Corrected launcher integrity mismatch."
)

require(
    session["process_id"]
    == audit["process_id"]
    == health["process_id"]
    == regression["server_process_id"]
    == final["server_process_id"],
    "Server process evidence mismatch."
)

print("Guard control-tested version: PASS")
print("Corrected launcher version: PASS")
print("Server process evidence chain: PASS")

print("\n[3] AI RUNTIME VERIFICATION")

checks = {
    "Independent Python environment":
        python_report["independent_python_environment"] is True,

    "CUDA runtime":
        python_report["cuda_runtime_verified"] is True,

    "Python packages":
        python_report["verified_packages"] == 59,

    "Library imports":
        python_report["verified_library_imports"] == 17,

    "Functional checks":
        python_report["functional_checks_passed"] == 8,

    "Direct Fusion regression":
        python_report["direct_regression_checks"] == 35,

    "Guard control tests":
        control["tests_passed"] == 12,

    "FastAPI health":
        final["health_checks_passed"] == 11,

    "API regression cases":
        final["regression_cases_passed"] == 5,

    "API regression checks":
        final["regression_checks_passed"] == 35,

    "Visualizations":
        final["visualizations_verified"] == 20,

    "Blocked external accesses":
        final["blocked_access_count"] == 0,

    "Forbidden Python modules":
        final["forbidden_loaded_modules"] == 0,

    "Forbidden sys.path entries":
        final["forbidden_sys_path_entries"] == 0,

    "Final Python environment":
        final["final_python_environment_verified"] is True,

    "Final access audit":
        final["final_access_audit_completed"] is True,

    "Corrected shutdown":
        session["status"] == "EXITED"
        and session["shutdown_reason"] == "KEYBOARD_INTERRUPT"
        and session["lifespan_shutdown_completed"] is True,

    "Server processes exited":
        final["guarded_server_exited"] is True,

    "Ports free":
        final["ports_free"] is True
}

for name, passed in checks.items():
    require(passed, f"Failed check: {name}")
    print(f"{name}: PASS")

print("\n[4] FINAL REPORT")

report = {
    "status": "PASS",
    "completed_at": datetime.now().isoformat(),
    "application_root": str(APP),

    "verification_scope":
        "FULL_FUSION_V6_PYTHON_FASTAPI_TESTED_RUNTIME",

    "evidence_reports_verified": len(reports),
    "linked_evidence_hashes_verified": len(linked_files),
    "final_checks_passed": len(checks),

    "verified_packages": 59,
    "verified_library_imports": 17,
    "functional_checks_passed": 8,
    "guard_control_tests_passed": 12,
    "direct_fusion_regression_checks": 35,
    "fastapi_health_checks_passed": 11,
    "api_regression_cases_passed": 5,
    "api_regression_checks_passed": 35,
    "visualizations_verified": 20,

    "blocked_external_accesses": 0,
    "forbidden_python_modules": 0,
    "forbidden_sys_path_entries": 0,

    "local_fusion_unique_paths":
        final["local_fusion_unique_paths"],

    "local_application_unique_paths":
        final["local_application_unique_paths"],

    "mean_api_seconds":
        final["mean_api_seconds"],

    "server_process_id":
        final["server_process_id"],

    "independent_python_environment_verified": True,
    "cuda_runtime_verified": True,
    "local_fusion_runtime_verified": True,
    "guard_control_tests_completed": True,
    "guarded_fastapi_regression_completed": True,
    "final_access_audit_completed": True,
    "shutdown_fix_runtime_verified": True,
    "graceful_shutdown_verified": True,

    "ai_runtime_independence_verified_within_test_scope": True,

    "production_startup_guard_verified": False,
    "aspnet_sql_integrated_independence_verified": False,
    "native_os_access_monitoring": False,
    "full_system_independence_verified": False,
    "clinical_validation_completed": False,

    "limitations": [
        "Python audit covers monitored open events.",
        "Native C/CUDA and OS-level file access are not monitored.",
        "Regression uses five fixed reference radiographs.",
        "Regression verifies reproducibility, not clinical accuracy.",
        "Visualization checks verify technical readability.",
        "Guarded test launcher is not the production launcher.",
        "System-level ASP.NET and SQL verification remains pending.",
        "Python base installation and system runtimes remain required."
    ],

    "evidence_sha256": evidence_hashes,

    "linked_evidence_sha256": {
        key: sha256(path)
        for key, path in linked_files.items()
    }
}

output = (
    TOOLS / "ai_runtime_independence_final_verification.json"
)

require(
    not output.exists(),
    "Final report already exists."
)

output.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("Final report: SAVED")

print("\n" + "=" * 65)
print("AI runtime independence: PASS WITHIN TEST SCOPE")
print("Final verification checks:", len(checks))
print("External project access attempts: 0")
print("Shutdown correction: RUNTIME VERIFIED")
print("Full system integration: PENDING")
print("Report:", output.name)
print("STATUS: PASS")
print("=" * 65)
