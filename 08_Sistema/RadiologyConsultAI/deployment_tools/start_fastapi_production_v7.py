import os
import sys
import json
import socket
import hashlib

from pathlib import Path
from datetime import datetime

from runtime_independence_guard import (
    RuntimeIndependenceGuard,
    APP,
    SERVICE,
    TOOLS
)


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



def verify_v7_runtime():

    manifest_path = SERVICE / "fusion_v7/deployment_manifest.json"

    require(
        sha256(manifest_path) == "3449c6a6b272af7c08866b2ba79b786811f6bf75b419104a63f228a9851d82de",
        "V7 deployment manifest integrity mismatch."
    )

    manifest = read_json(manifest_path)

    require(manifest["status"] == "FROZEN", "V7 runtime is not frozen.")
    require(manifest["method"] == "V7_K5_ABCD_HGB", "Unexpected V7 method.")

    for relative, expected in manifest["files"].items():

        path = (SERVICE / relative).resolve()

        require(
            path.is_relative_to(SERVICE.resolve()),
            "External V7 runtime file."
        )

        require(
            path.is_file() and sha256(path) == expected,
            f"V7 runtime integrity mismatch: {relative}"
        )

    print("V7 deployment integrity: PASS", flush=True)

    return sha256(manifest_path)



# ULTRALYTICS_GIT_METADATA_ISOLATION
def isolate_ultralytics_git_metadata():
    import importlib.abc
    import importlib.machinery

    module_name = "ultralytics.utils.git"

    if module_name in sys.modules:
        raise RuntimeError(
            "Ultralytics Git module loaded before isolation."
        )

    expected = (
        SERVICE / ".venv/Lib/site-packages/"
        "ultralytics/utils/git.py"
    ).resolve()

    class IsolatedGitLoader(importlib.abc.Loader):

        def __init__(self, original):
            self.original = original

        def create_module(self, spec):
            return self.original.create_module(spec)

        def exec_module(self, module):
            self.original.exec_module(module)

            git_repo = getattr(module, "GitRepo", None)

            if git_repo is None or not hasattr(
                git_repo, "_find_root"
            ):
                raise RuntimeError(
                    "Unsupported Ultralytics Git implementation."
                )

            # Git metadata is not required for inference.
            # Do not discover or read external repositories.
            git_repo._find_root = staticmethod(
                lambda path: None
            )

            print(
                "Ultralytics Git metadata: disabled",
                flush=True
            )

    class IsolatedGitFinder(importlib.abc.MetaPathFinder):

        def find_spec(self, fullname, path=None, target=None):

            if fullname != module_name:
                return None

            spec = importlib.machinery.PathFinder.find_spec(
                fullname, path
            )

            if (
                spec is None
                or spec.loader is None
                or spec.origin is None
                or Path(spec.origin).resolve() != expected
            ):
                raise RuntimeError(
                    "Unexpected Ultralytics Git module origin."
                )

            spec.loader = IsolatedGitLoader(spec.loader)

            return spec

    sys.meta_path.insert(0, IsolatedGitFinder())



def selected_device():
    config = APP / "system_runtime/device_config.json"
    device = read_json(config)["device"] if config.exists() else "cuda:0"

    require(device in ("cpu", "cuda:0"), "Invalid execution device.")
    return device


def verify_cpu_runtime():
    manifest_path = SERVICE / "fusion_v7/cpu_deployment_manifest.json"

    require(
        sha256(manifest_path) == "89e614c1a9ee8b311bed764894a528ae23fed4f697d936371bc2a00ea519c68a",
        "CPU deployment manifest mismatch."
    )

    manifest = read_json(manifest_path)

    for name, expected in manifest["files"].items():
        path = (SERVICE / name).resolve()

        require(
            path.is_relative_to(SERVICE.resolve()),
            "External CPU runtime file."
        )

        require(
            path.is_file() and sha256(path) == expected,
            f"CPU runtime integrity mismatch: {name}"
        )

    print("CPU deployment integrity: PASS", flush=True)
    return sha256(manifest_path)


def main():
    device = selected_device()

    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    isolate_ultralytics_git_metadata()

    print("=" * 65, flush=True)
    print("GUARDED FASTAPI - FULL FUSION V7", flush=True)
    print("=" * 65, flush=True)

    require(
        sys.flags.optimize == 0,
        "Python optimization mode is not allowed."
    )

    control = read_json(
        TOOLS / "independence_guard_control_verification.json"
    )

    require(
        control["status"] == "PASS",
        "Guard control verification failed."
    )

    require(
        control["tests_passed"] == 12,
        "Incomplete guard control tests."
    )

    guard_hash = sha256(
        TOOLS / "runtime_independence_guard.py"
    )

    require(
        guard_hash.lower() ==
        control["guard_sha256"].lower(),
        "Guard source integrity mismatch."
    )

    state = read_json(
        APP / "system_runtime/system_processes.json"
    )

    require(
        state["status"] == "STOPPED",
        "Production system must be stopped."
    )

    import argparse
    import re

    parser = argparse.ArgumentParser(
        description="Full Fusion V7 production launcher"
    )

    parser.add_argument(
        "--session-id",
        required=True
    )

    args = parser.parse_args()

    require(
        re.fullmatch(
            r"[A-Za-z0-9_-]{1,100}",
            args.session_id
        ) is not None,
        "Invalid production session identifier."
    )

    sessions_root = (
        TOOLS / "guarded_sessions"
    )

    sessions_root.mkdir(
        parents=True,
        exist_ok=True
    )

    session_dir = (
        sessions_root / args.session_id
    ).resolve()

    require(
        session_dir.parent == sessions_root.resolve(),
        "Invalid production session directory."
    )

    session_dir.mkdir(
        parents=False,
        exist_ok=False
    )

    audit_path = session_dir / "access_audit.json"
    session_path = session_dir / "session.json"


    require(
        not audit_path.exists(),
        "Previous guarded audit exists."
    )

    require(
        not session_path.exists(),
        "Previous guarded session exists."
    )

    print("Guard control tests: 12/12 PASS", flush=True)
    print("Guard source integrity: PASS", flush=True)
    print("Production system: STOPPED", flush=True)

    sys.path.insert(0, str(SERVICE))
    os.chdir(SERVICE)

    guard = RuntimeIndependenceGuard(
        audit_path
    ).install()

    environment = guard.verify_environment()

    require(
        guard.installed,
        "Independence guard was not installed."
    )

    print("Runtime independence guard: ACTIVE", flush=True)
    print("Local Python environment: PASS", flush=True)

    v7_manifest_hash = verify_v7_runtime()
    cpu_manifest_hash = verify_cpu_runtime() if device == "cpu" else None

    with socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM
    ) as listener:

        listener.setsockopt(
            socket.SOL_SOCKET,
            socket.SO_EXCLUSIVEADDRUSE,
            1
        )

        listener.bind(("127.0.0.1", 8000))

        print("Port 8000: RESERVED", flush=True)

        session = {
            "status": "STARTING",
            "started_at": datetime.now().isoformat(),
            "process_id": os.getpid(),
            "parent_process_id": os.getppid(),
            "application_root": str(APP),
            "guard_sha256": guard_hash,
            "launcher_sha256": sha256(
                Path(__file__).resolve()
            ),
            "guard_installed": True,
            "deployment_version": "7.0",
            "device": device,
            "cpu_manifest_sha256": cpu_manifest_hash,
            "deployment_manifest_sha256": v7_manifest_hash,
            "environment": environment,
            "audit_report": str(audit_path),
            "host": "127.0.0.1",
            "port": 8000
        }

        session_path.write_text(
            json.dumps(
                session,
                indent=2,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        import uvicorn

        config = uvicorn.Config(
            app="main_v7_cpu:app" if device == "cpu" else "main_v7:app",
            host="127.0.0.1",
            port=8000,
            reload=False,
            workers=1,
            log_level="info"
        )

        server = uvicorn.Server(config)

        print(
            "Starting Full Fusion V7 with active guard...",
            flush=True
        )

        try:

            server.run(sockets=[listener])

            require(
                server.started,
                "FastAPI did not complete startup."
            )

            session["status"] = "EXITED"

        except KeyboardInterrupt as exc:

            if (
                server.started
                and server.should_exit
                and not server.force_exit
                and server.lifespan.shutdown_event.is_set()
                and not server.lifespan.shutdown_failed
                and not server.lifespan.error_occurred
            ):

                session["status"] = "EXITED"
                session["shutdown_reason"] = "KEYBOARD_INTERRUPT"
                session["lifespan_shutdown_completed"] = True

            else:

                session["status"] = "FAILED"
                session["error"] = repr(exc)

                raise

        except BaseException as exc:

            session["status"] = "FAILED"
            session["error"] = repr(exc)

            raise

        finally:

            session["completed_at"] = (
                datetime.now().isoformat()
            )

            session_path.write_text(
                json.dumps(
                    session,
                    indent=2,
                    ensure_ascii=False
                ),
                encoding="utf-8"
            )

            audit = guard.write_report()

            print(
                "Blocked project access attempts:",
                audit["blocked_access_count"],
                flush=True
            )

            print(
                "Local Fusion files accessed:",
                audit["local_fusion_unique_paths"],
                flush=True
            )

            print(
                "Guard audit report: SAVED",
                flush=True
            )


if __name__ == "__main__":
    main()
