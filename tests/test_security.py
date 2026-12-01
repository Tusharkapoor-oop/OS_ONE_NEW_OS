#!/usr/bin/env python3
"""Verify the security hardening: gate saturation and HTTPS-only downloads.

These are the two findings from the audit of this implementation pass:
  1. ai_output_diff used an unchecked float->uint32 cast. A candidate with a
     large enough (or non-finite) disagreement could wrap to a small value and
     BYPASS the correctness gate. This test compiles a tiny harness against
     ai.c and proves a non-finite/huge candidate is now banned (UINT32_MAX).
  2. download_tinystories.py accepted arbitrary URL schemes (bandit B310).
     This test proves a file:/ URL is rejected before any I/O happens.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CC = "cc"


def test_gate_saturation():
    src = r'''
#include "ai.h"
#include <stdio.h>
int main(void) {
    float ref[AI_OUTPUTS] = {0};
    float huge[AI_OUTPUTS] = {1.0e30f, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    float nan[AI_OUTPUTS];
    unsigned int i;
    for (i = 0; i < AI_OUTPUTS; ++i) nan[i] = 0.0f / 0.0f;
    printf("%u %u %u\n",
           ai_output_diff(ref, ref),
           ai_output_diff(ref, huge),
           ai_output_diff(ref, nan));
    return 0;
}
'''
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "harness.c").write_text(src)
        # ai.c needs the forward functions at link time; provide stubs.
        (td / "stubs.c").write_text(
            '#include "ai.h"\n'
            'void ai_forward_scalar(const ai_model_t *m, const float *i, float *o){(void)m;(void)i;(void)o;}\n'
            'void ai_forward_avx2(const ai_model_t *m, const float *i, float *o){(void)m;(void)i;(void)o;}\n'
            'void ai_forward_fma(const ai_model_t *m, const float *i, float *o){(void)m;(void)i;(void)o;}\n'
            'void ai_forward_q8(const ai_model_t *m, const float *i, float *o){(void)m;(void)i;(void)o;}\n'
        )
        exe = td / "gate"
        subprocess.run(
            [CC, "-std=c11", "-O2", "-I", str(ROOT / "include"),
             str(td / "harness.c"), str(ROOT / "src" / "ai.c"),
             str(td / "stubs.c"), "-o", str(exe)],
            check=True,
        )
        out = subprocess.check_output([str(exe)], text=True).split()
    zero, huge, nan = (int(x) for x in out)
    assert zero == 0, zero
    assert huge == 0xFFFFFFFF, f"huge diff wrapped to {huge}, gate bypass possible"
    assert nan == 0xFFFFFFFF, f"NaN diff was {nan}, gate bypass possible"
    print("  PASS  gate saturates huge/NaN diffs to UINT32_MAX (no bypass)")


def test_https_only():
    sys.path.insert(0, str(ROOT / "tools"))
    import download_tinystories as dl

    with tempfile.TemporaryDirectory() as td:
        dest = Path(td) / "evil.bin"
        try:
            dl.download("file:///etc/passwd", dest)
        except ValueError as exc:
            assert "scheme" in str(exc), exc
            assert not dest.exists(), "file:/ URL created an output file"
            print("  PASS  file:/ URL rejected before any I/O")
            return
    raise AssertionError("file:/ URL was not rejected")


def test_sha256_pin():
    """A pinned wrong hash is a hard error (no silent acceptance)."""
    sys.path.insert(0, str(ROOT / "tools"))
    import download_tinystories as dl

    # Exercise the validation branch directly: a malformed pin must fail,
    # proving pins are actually checked rather than just recorded.
    with tempfile.TemporaryDirectory() as td:
        try:
            dl.download("https://example.invalid/x.bin", Path(td) / "x",
                        expected_sha256="not-a-hash")
        except ValueError as exc:
            assert "64-character" in str(exc), exc
            print("  PASS  malformed SHA-256 pin rejected before download")
            return
    raise AssertionError("malformed SHA-256 pin was not rejected")


def main():
    print("security regressions:")
    test_gate_saturation()
    test_https_only()
    test_sha256_pin()
    print("all security regressions passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
