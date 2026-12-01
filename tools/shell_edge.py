#!/usr/bin/env python3
"""Boot the AI OS in QEMU and exercise the interactive shell EDGE CASES.

Complements tools/shell_smoke.py (happy path) with malformed/defensive cases:
  - empty command (bare newline)
  - unknown command
  - predict with no argument / out-of-range / non-numeric / overflow
  - ask with no text
  - backspace editing
  - clear
  - a long line that exceeds the 80-byte shell buffer
  - exit alias for shutdown
All commands are sent only after the prompt is observed, so this is deterministic.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

EXIT_KERNEL_DONE = (0x10 << 1) | 1  # 33


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qemu", default="qemu-system-x86_64")
    parser.add_argument("--iso", type=Path, default=Path("build/ai-os-lab.iso"))
    parser.add_argument("--memory", default="256M")
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()

    if args.timeout <= 0:
        print("error: --timeout must be positive", file=sys.stderr)
        return 1

    if not args.iso.exists():
        print(f"error: ISO not found: {args.iso}", file=sys.stderr)
        return 1

    log = Path("build/shell-edge.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    log.unlink(missing_ok=True)

    command = [
        args.qemu, "-m", args.memory, "-cdrom", str(args.iso),
        "-display", "none", "-no-reboot",
        "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04",
        "-serial", "stdio",
    ]
    try:
        with log.open("wb") as out:
            proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=out,
                                    stderr=subprocess.STDOUT)
    except FileNotFoundError:
        print(f"error: QEMU executable not found: {args.qemu}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: could not launch QEMU: {exc}", file=sys.stderr)
        return 1
    if proc.stdin is None:
        print("error: failed to open QEMU stdin", file=sys.stderr)
        return 1

    def read_log() -> str:
        try:
            return log.read_text(errors="replace").replace("\r", "")
        except OSError:
            return ""

    def wait_for(prompt_index: int) -> bool:
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            if read_log().count("kernel> ") > prompt_index:
                return True
            if proc.poll() is not None:
                return False
            time.sleep(0.05)
        return False

    # (command bytes, expected text in output, description)
    cases = [
        (b"\n", "kernel> ", "empty line keeps shell alive"),
        (b"bogus\n", "unknown command; type 'help'.", "unknown command"),
        (b"predict\n", "usage: predict N", "predict without argument"),
        (b"predict 9999\n", "usage: predict N", "predict out of range"),
        (b"predict abc\n", "usage: predict N", "predict non-numeric"),
        (b"predict 4294967296\n", "usage: predict N", "predict uint32 overflow"),
        (b"predict -1\n", "usage: predict N", "predict negative"),
        (b"ask\n", "usage: ask TEXT", "ask without text"),
        (b"helx\x08p\n", "help       show this command list", "backspace edit to 'help'"),
        (b"clear\n", "kernel> ", "clear terminal"),
        (b"A" * 200 + b"\n", "kernel> ", "overlong line does not crash"),
        (b"status\n", "KERNEL STATUS", "shell still works after edge cases"),
    ]

    failures = []
    try:
        if not wait_for(0):
            print("error: shell prompt never appeared", file=sys.stderr)
            print(read_log()[-800:], file=sys.stderr)
            return 1
        index = 0
        for payload, expected, description in cases:
            try:
                proc.stdin.write(payload)
                proc.stdin.flush()
            except (BrokenPipeError, OSError):
                failures.append(f"{description}: QEMU stdin closed unexpectedly")
                break
            if not wait_for(index + 1):
                failures.append(f"{description}: no prompt after command")
                break
            index += 1
            if expected not in read_log():
                failures.append(f"{description}: expected text not found")
        proc.stdin.write(b"exit\n")  # exit alias
        proc.stdin.flush()
        try:
            proc.wait(timeout=max(1.0, args.timeout))
        except subprocess.TimeoutExpired:
            proc.kill()
            failures.append("exit alias did not shut down QEMU")
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()

    status = proc.returncode
    text = read_log()
    print(f"shell edge cases: {len(cases) - len(failures)}/{len(cases)} passed")
    for failure in failures:
        print("  FAIL  " + failure)
    if status not in (0, EXIT_KERNEL_DONE):
        failures.append(f"qemu exit status {status}")
    if "shutting down." not in text:
        failures.append("no clean shutdown message")
    if not failures:
        print("all shell edge cases passed")
    else:
        print("--- transcript tail ---\n" + text[-1500:], file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
