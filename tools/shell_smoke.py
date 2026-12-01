#!/usr/bin/env python3
"""Boot the AI OS in QEMU, drive the interactive shell, and verify responses.

Unlike a plain pipe (where QEMU/GRUB can consume the first byte before the
shell starts), this harness waits for the ``kernel> `` prompt in the captured
serial output before sending each command, so scripted shell tests are
deterministic. QEMU's stdout is written to a file we can poll; its stdin is a
pipe we write commands into.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

EXIT_KERNEL_DONE = (0x10 << 1) | 1  # 33


def first_bytes_lost(log_text: str) -> bool:
    """True if a command was echoed missing its first character."""
    for line in log_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("kernel> "):
            command = stripped[len("kernel> "):].strip()
            if command in ("elp", "tatus", "hutdown", "redict 0"):
                return True
    return False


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

    log = Path("build/shell-smoke.log")
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.unlink(missing_ok=True)
    except OSError as exc:
        print(f"error: cannot prepare log file: {exc}", file=sys.stderr)
        return 1

    command = [
        args.qemu, "-m", args.memory, "-cdrom", str(args.iso),
        "-display", "none", "-no-reboot",
        "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04",
        "-serial", "stdio",
    ]
    try:
        with log.open("wb") as out:
            proc = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=out,
                stderr=subprocess.STDOUT,
            )
    except FileNotFoundError:
        print(f"error: QEMU executable not found: {args.qemu}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: could not launch QEMU: {exc}", file=sys.stderr)
        return 1

    def read_log() -> str:
        try:
            return log.read_text(errors="replace").replace("\r", "")
        except OSError:
            return ""

    def wait_for_prompt(after: int = 0) -> bool:
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            text = read_log()
            # Count prompts; wait until there are more than `after` of them.
            if text.count("kernel> ") > after:
                return True
            if proc.poll() is not None:
                return False
            time.sleep(0.05)
        return False

    try:
        if not wait_for_prompt(after=0):
            print("error: shell prompt never appeared", file=sys.stderr)
            print(read_log()[-800:], file=sys.stderr)
            return 1

        def send(cmd: str, expected: str, prompt_index: int) -> bool:
            if proc.stdin is None:
                return False
            try:
                proc.stdin.write(cmd.encode("ascii") + b"\n")
                proc.stdin.flush()
            except (BrokenPipeError, OSError):
                return False
            if not wait_for_prompt(after=prompt_index):
                return False
            return expected in read_log()

        # Abort on the first failure instead of waiting 3x the timeout.
        ok_help = send("help", "help       show this command list", 1)
        if not ok_help:
            print("error: 'help' command failed; aborting", file=sys.stderr)
            print(read_log()[-800:], file=sys.stderr)
            proc.kill()
            return 1
        ok_status = send("status", "KERNEL STATUS", 2)
        if not ok_status:
            print("error: 'status' command failed; aborting", file=sys.stderr)
            print(read_log()[-800:], file=sys.stderr)
            proc.kill()
            return 1
        if proc.stdin is not None:
            try:
                proc.stdin.write(b"shutdown\n")
                proc.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
        try:
            proc.wait(timeout=max(1.0, args.timeout))
        except subprocess.TimeoutExpired:
            proc.kill()
            print("error: QEMU did not exit after 'shutdown'", file=sys.stderr)
            return 1
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()

    status = proc.returncode
    text = read_log()
    checks = {
        "boot completed": "RUN COMPLETE" in text,
        "help command ran": ok_help,
        "status command ran": ok_status,
        "clean shutdown": "shutting down." in text,
        "no lost first byte": not first_bytes_lost(text),
        "qemu clean exit": status in (0, EXIT_KERNEL_DONE),
    }
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not all(checks.values()):
        print(f"QEMU exit status: {status}", file=sys.stderr)
        print("--- transcript tail ---\n" + text[-1200:], file=sys.stderr)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
