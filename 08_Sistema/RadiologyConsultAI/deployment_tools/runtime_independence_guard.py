import os
import sys
import json
import atexit
import threading

from pathlib import Path
from datetime import datetime
from collections import Counter


APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[2]
SERVICE = APP / "ai-service"
LOCAL_VENV = SERVICE / ".venv"
FUSION = SERVICE / "fusion_v6"
TOOLS = APP / "deployment_tools"

PROTECTED = {
    "ORIGINAL_APPLICATION": ROOT / "RadiologyConsultAI",
    "ORIGINAL_RESEARCH": ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas",
    "ORIGINAL_VENV": ROOT / ".venv"
}


class RuntimeIndependenceGuard:

    def __init__(self, report_path):

        self.report_path = Path(report_path).resolve()

        if not self.report_path.is_relative_to(TOOLS):
            raise ValueError(
                "Report must be inside deployment_tools."
            )

        self.installed = False
        self.started_at = datetime.now().isoformat()

        self.blocked_accesses = Counter()
        self.local_fusion_accesses = Counter()
        self.local_application_accesses = Counter()

        self.events = Counter()
        self.thread_state = threading.local()
        self.lock = threading.RLock()

        self.root = ROOT.resolve()
        self.app = APP.resolve()
        self.fusion = FUSION.resolve()

        self.protected = {
            name: path.resolve()
            for name, path in PROTECTED.items()
        }

    def classify_path(self, value):

        if isinstance(value, int):
            return "FILE_DESCRIPTOR", None

        if not isinstance(
            value,
            (str, bytes, os.PathLike)
        ):
            return "UNSUPPORTED_PATH", None

        path = Path(
            os.fsdecode(value)
        ).resolve()

        if path.is_relative_to(self.fusion):
            return "LOCAL_FUSION", path

        if path.is_relative_to(self.app):
            return "LOCAL_APPLICATION", path

        for name, protected in self.protected.items():

            if path.is_relative_to(protected):
                return name, path

        if path.is_relative_to(self.root):
            return "OTHER_OLD_PROJECT_PATH", path

        return "EXTERNAL_RUNTIME", path

    def audit_hook(self, event, args):

        if event != "open":
            return

        if not args:
            return

        if getattr(
            self.thread_state,
            "inside_hook",
            False
        ):
            return

        self.thread_state.inside_hook = True

        try:

            category, path = self.classify_path(
                args[0]
            )

            with self.lock:

                self.events[category] += 1

                if category == "LOCAL_FUSION":

                    self.local_fusion_accesses[
                        str(path)
                    ] += 1

                elif category == "LOCAL_APPLICATION":

                    self.local_application_accesses[
                        str(path)
                    ] += 1

                elif category in {
                    "ORIGINAL_APPLICATION",
                    "ORIGINAL_RESEARCH",
                    "ORIGINAL_VENV",
                    "OTHER_OLD_PROJECT_PATH"
                }:

                    self.blocked_accesses[
                        str(path)
                    ] += 1

                    raise PermissionError(
                        "INDEPENDENCE GUARD: "
                        f"{category}: {path}"
                    )

        finally:

            self.thread_state.inside_hook = False

    def verify_environment(self):

        if Path(sys.prefix).resolve() != LOCAL_VENV.resolve():
            raise RuntimeError(
                "Incorrect Python environment."
            )

        expected = (
            LOCAL_VENV / "Scripts/python.exe"
        ).resolve()

        if Path(sys.executable).resolve() != expected:
            raise RuntimeError(
                "Incorrect Python executable."
            )

        invalid_paths = []

        for value in sys.path:

            category, path = self.classify_path(
                value or os.getcwd()
            )

            if category in {
                "ORIGINAL_APPLICATION",
                "ORIGINAL_RESEARCH",
                "ORIGINAL_VENV",
                "OTHER_OLD_PROJECT_PATH"
            }:
                invalid_paths.append(str(path))

        if invalid_paths:

            raise RuntimeError(
                f"Forbidden sys.path entries: {invalid_paths}"
            )

        invalid_modules = []

        for name, module in list(sys.modules.items()):

            value = getattr(
                module,
                "__file__",
                None
            )

            if not value:
                continue

            category, path = self.classify_path(value)

            if category in {
                "ORIGINAL_APPLICATION",
                "ORIGINAL_RESEARCH",
                "ORIGINAL_VENV",
                "OTHER_OLD_PROJECT_PATH"
            }:

                invalid_modules.append({
                    "module": name,
                    "path": str(path)
                })

        if invalid_modules:

            raise RuntimeError(
                f"Forbidden loaded modules: {invalid_modules}"
            )

        return {
            "python_executable": sys.executable,
            "python_prefix": sys.prefix,
            "python_base_prefix": sys.base_prefix,
            "forbidden_sys_path_entries": invalid_paths,
            "forbidden_loaded_modules": invalid_modules
        }

    def install(self):

        if self.installed:
            raise RuntimeError(
                "Guard is already installed."
            )

        self.verify_environment()

        sys.addaudithook(self.audit_hook)

        self.installed = True

        atexit.register(self.write_report)

        return self

    def write_report(self):

        try:

            environment = self.verify_environment()
            environment_valid = True

        except Exception as exc:

            environment = {
                "error": str(exc)
            }

            environment_valid = False

        with self.lock:

            report = {
                "status": "AUDIT_COMPLETE",
                "started_at": self.started_at,
                "completed_at": datetime.now().isoformat(),
                "process_id": os.getpid(),
                "parent_process_id": os.getppid(),
                "application_root": str(APP),
                "protected_project_root": str(ROOT),
                "protected_locations": {
                    name: str(path)
                    for name, path in self.protected.items()
                },
                "guard_installed": self.installed,
                "environment_valid": environment_valid,
                "environment": environment,
                "event_counts": dict(self.events),
                "blocked_access_count": sum(
                    self.blocked_accesses.values()
                ),
                "blocked_unique_paths": len(
                    self.blocked_accesses
                ),
                "blocked_accesses": dict(
                    self.blocked_accesses
                ),
                "local_fusion_unique_paths": len(
                    self.local_fusion_accesses
                ),
                "local_fusion_accesses": dict(
                    self.local_fusion_accesses
                ),
                "local_application_unique_paths": len(
                    self.local_application_accesses
                ),
                "local_application_accesses": dict(
                    self.local_application_accesses
                ),
                "audit_scope": "PYTHON_OPEN_EVENTS",
                "native_os_access_monitoring": False,
                "full_system_independence_verified": False
            }

        temporary = self.report_path.with_suffix(
            ".json.tmp"
        )

        temporary.write_text(
            json.dumps(
                report,
                indent=2,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        temporary.replace(self.report_path)

        return report
