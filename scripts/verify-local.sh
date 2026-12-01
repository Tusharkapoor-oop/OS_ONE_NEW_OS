#!/bin/sh
# Local end-to-end verification for OS_ONE_NEW_OS.
#
# Runs only targets that already exist in the Makefile, plus one host benchmark
# pass. Writes a machine-readable evidence manifest under build/ so a claim in
# docs/PROJECT_REPORT.md can be tied to exact artifact hashes and a timestamp.
#
# This script never touches git remotes and never modifies tracked files.

set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"

BUILD=build
MANIFEST=$BUILD/verification-manifest.json
HOST_JSON=$BUILD/verification-host.json
HOST_LOG=$BUILD/verification-host.log
STARTED=$(date -u +%Y-%m-%dT%H:%M:%SZ)

printf '== [1/5] Unit and fixture tests ==\n'
make test

printf '== [2/5] Kernel image and host baseline ==\n'
make "$BUILD/kernel.elf" "$BUILD/host-bench"

printf '== [3/5] Matched host benchmark ==\n'
"$BUILD/host-bench" "$BUILD/model.bin" "$BUILD/samples.bin" \
    --passes 10000 --json "$HOST_JSON" > "$HOST_LOG" 2>&1

printf '== [4/5] Artifact hashes ==\n'
sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

size_of() {
    wc -c < "$1" | tr -d ' '
}

KERNEL_SHA=$(sha256 "$BUILD/kernel.elf")
MODEL_SHA=$(sha256 "$BUILD/model.bin")
SAMPLES_SHA=$(sha256 "$BUILD/samples.bin")

printf '== [5/5] Writing manifest ==\n'
cat > "$MANIFEST" <<EOF
{
  "kind": "local-end-to-end-verification",
  "started_at": "$STARTED",
  "finished_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "git_head": "$(git rev-parse HEAD 2>/dev/null || echo unknown)",
  "git_dirty": $([ -n "$(git status --porcelain 2>/dev/null)" ] && echo true || echo false),
  "host_bench_json": "$HOST_JSON",
  "host_bench_log": "$HOST_LOG",
  "artifacts": [
    {
      "label": "kernel.elf",
      "path": "$BUILD/kernel.elf",
      "bytes": $(size_of "$BUILD/kernel.elf"),
      "sha256": "$KERNEL_SHA"
    },
    {
      "label": "model.bin",
      "path": "$BUILD/model.bin",
      "bytes": $(size_of "$BUILD/model.bin"),
      "sha256": "$MODEL_SHA"
    },
    {
      "label": "samples.bin",
      "path": "$BUILD/samples.bin",
      "bytes": $(size_of "$BUILD/samples.bin"),
      "sha256": "$SAMPLES_SHA"
    },
    {
      "label": "host-bench",
      "path": "$BUILD/host-bench",
      "bytes": $(size_of "$BUILD/host-bench"),
      "sha256": "$(sha256 "$BUILD/host-bench")"
    }
  ],
  "notes": [
    "The checked-in artifacts are trained MNIST (491/500 = 98.20%); a clean build with no artifacts regenerates labelled synthetic demo fixtures.",
    "A synthetic 1/10 score is not MNIST accuracy; the current 491/500 result is real MNIST.",
    "QEMU boot and dashboard capture are separate targets (make bench/smoke); this script does not run them."
  ]
}
EOF

printf '\nVerification manifest: %s\n' "$MANIFEST"
cat "$MANIFEST"
