import argparse
import ctypes
import json
import os
import time

from ctypes import wintypes


kernel32 = ctypes.WinDLL(
    "kernel32",
    use_last_error=True
)

kernel32.FreeConsole.argtypes = []
kernel32.FreeConsole.restype = wintypes.BOOL

kernel32.AttachConsole.argtypes = [
    wintypes.DWORD
]
kernel32.AttachConsole.restype = wintypes.BOOL

kernel32.GetConsoleProcessList.argtypes = [
    ctypes.POINTER(wintypes.DWORD),
    wintypes.DWORD
]
kernel32.GetConsoleProcessList.restype = wintypes.DWORD

kernel32.SetConsoleCtrlHandler.argtypes = [
    ctypes.c_void_p,
    wintypes.BOOL
]
kernel32.SetConsoleCtrlHandler.restype = wintypes.BOOL

kernel32.GenerateConsoleCtrlEvent.argtypes = [
    wintypes.DWORD,
    wintypes.DWORD
]
kernel32.GenerateConsoleCtrlEvent.restype = wintypes.BOOL


def checked(result, operation):

    if not result:
        error = ctypes.get_last_error()

        raise RuntimeError(
            f"{operation} failed: Windows error {error}"
        )


def get_console_processes():

    size = 64

    while True:

        buffer = (wintypes.DWORD * size)()

        count = kernel32.GetConsoleProcessList(
            buffer,
            size
        )

        checked(
            count,
            "GetConsoleProcessList"
        )

        if count <= size:

            return {
                int(buffer[index])
                for index in range(count)
            }

        size = count


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pid",
        type=int,
        required=True
    )

    parser.add_argument(
        "--allowed-pids",
        type=int,
        nargs="+",
        required=True
    )

    parser.add_argument(
        "--inspect-only",
        action="store_true"
    )

    args = parser.parse_args()

    allowed = set(args.allowed_pids)

    if args.pid not in allowed:
        raise RuntimeError(
            "Target PID is not in allowed process list."
        )

    own_pid = os.getpid()

    result = {
        "target_pid": args.pid,
        "helper_pid": own_pid,
        "inspect_only": args.inspect_only,
        "signal_sent": False
    }

    kernel32.FreeConsole()

    attached = False

    try:

        checked(
            kernel32.AttachConsole(args.pid),
            "AttachConsole"
        )

        attached = True

        checked(
            kernel32.SetConsoleCtrlHandler(
                None,
                True
            ),
            "SetConsoleCtrlHandler"
        )

        members = get_console_processes()

        foreign = members - allowed - {own_pid}

        result["console_processes"] = sorted(
            members - {own_pid}
        )

        result["unexpected_processes"] = sorted(
            foreign
        )

        if args.pid not in members:
            raise RuntimeError(
                "Target process is not in attached console."
            )

        if foreign:
            raise RuntimeError(
                f"Unexpected console processes: {sorted(foreign)}"
            )

        if not args.inspect_only:

            checked(
                kernel32.GenerateConsoleCtrlEvent(
                    0,
                    0
                ),
                "GenerateConsoleCtrlEvent"
            )

            result["signal_sent"] = True

            time.sleep(1)

        result["status"] = "PASS"

    except Exception as exc:

        result["status"] = "FAIL"
        result["error"] = str(exc)

    finally:

        if attached:
            kernel32.FreeConsole()

    print(
        json.dumps(result),
        flush=True
    )

    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
