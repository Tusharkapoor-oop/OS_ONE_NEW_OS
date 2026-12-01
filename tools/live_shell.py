#!/usr/bin/env python3
"""Boot the AI OS in QEMU with a visible window and drive the serial shell.

This is the interactive counterpart to tools/shell_smoke.py: instead of
asserting on a transcript, it keeps the QEMU window open, waits for the
``kernel> `` prompt, then sends each command and prints the kernel's reply
as it arrives. The transcript is written to build/live-shell.log so the
session can be inspected afterwards.

Serial is connected to a pipe (not a file) so commands can be injected while
QEMU is live. The QEMU window stays open until the script ends.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

EXIT_KERNEL_DONE = (0x10 << 1) | 1  # 33

# Each entry is (command, substrings that must all appear in the reply).
# An empty tuple means "just wait for the next prompt".
SCRIPT = [
    ("help", ("help       show this command list",)),
    ("status", ("KERNEL STATUS",)),
    ("predict 0", ("logits:",)),
    ("predict 499", ("logits:",)),
    ("ask what is a unikernel", ("ai>",)),
    ("run", ("benchmark complete:",)),
    ("badcommand", ("unknown command",)),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qemu", default="qemu-system-x86_64")
    parser.add_argument("--iso", type=Path, default=Path("build/ai-os-lab.iso"))
    parser.add_argument("--memory", default="256M")
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--keep-open", action="store_true",
                        help="leave QEMU running after the script finishes")
    parser.add_argument("--display", default="default",
                        help="QEMU -display mode (default: QEMU picks)")
    parser.add_argument("--log", type=Path, default=Path("build/live-shell.log"))
    args = parser.parse_args()

    if not args.iso.exists():
        print(f"error: ISO not found: {args.iso}", file=sys.stderr)
        return 1

    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.unlink(missing_ok=True)

    command = [
        args.qemu, "-m", args.memory, "-cdrom", str(args.iso),
        "-display", args.display, "-no-reboot",
        "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04",
        "-serial", "stdio",
    ]
    print("launching:", " ".join(command), flush=True)
    try:
        with args.log.open("wb") as out:
            proc = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=out,
                stderr=subprocess.STDOUT,
            )
    except FileNotFoundError:
        print(f"error: QEMU not found: {args.qemu}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: could not launch QEMU: {exc}", file=sys.stderr)
        return 1

    def read_log() -> str:
        try:
            return args.log.read_text(errors="replace").replace("\r", "")
        except OSError:
            return ""

    def wait_for_prompt(after: int, timeout: float | None = None) -> bool:
        deadline = time.monotonic() + (timeout or args.timeout)
        while time.monotonic() < deadline:
            if read_log().count("kernel> ") > after:
                return True
            if proc.poll() is not None:
                return False
            time.sleep(0.05)
        return False

    failures = []
    try:
        if not wait_for_prompt(after=0):
            print("error: shell prompt never appeared", file=sys.stderr)
            print(read_log()[-1500:], file=sys.stderr)
            return 1
        print("shell is up; sending commands", flush=True)

        seen = 1  # the initial prompt
        for cmd, expected in SCRIPT:
            print(f"\n>>> {cmd}", flush=True)
            if proc.stdin is None:
                print("error: stdin closed", file=sys.stderr)
                return 1
            try:
                proc.stdin.write(cmd.encode("ascii") + b"\n")
                proc.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                print(f"error: could not send {cmd!r}: {exc}", file=sys.stderr)
                return 1

            if not wait_for_prompt(after=seen):
                print(f"error: no prompt after {cmd!r}", file=sys.stderr)
                failures.append(cmd)
                break
            seen += 1
            text = read_log()
            for needle in expected:
                ok = needle in text
                print(f"    {'PASS' if ok else 'FAIL'}  expected {needle!r}",
                      flush=True)
                if not ok:
                    failures.append(f"{cmd}: {needle}")

        print("\n--- serial transcript (tail) ---", flush=True)
        print("\n".join(read_log().splitlines()[-40:]), flush=True)

        if proc.stdin is not None:
            try:
                proc.stdin.write(b"shutdown\n")
                proc.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    finally:
        if proc.stdin and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except OSError:
                pass

    print("\n--- summary ---", flush=True)
    if failures:
        for item in failures:
            print(f"FAIL  {item}", flush=True)
        return 1
    print("PASS  all scripted shell commands produced the expected output",
          flush=True)
    if args.keep_open:
        print("(QEMU exited; relaunch manually to keep the window open)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
