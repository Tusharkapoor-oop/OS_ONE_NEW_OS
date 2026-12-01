#!/usr/bin/env python3
"""Download a small public TinyStories checkpoint for kernel integration."""

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_MODEL_BASE_URL = (
    "https://huggingface.co/karpathy/tinyllamas/resolve/main/"
)
DEFAULT_TOKENIZER_260K_URL = (
    DEFAULT_MODEL_BASE_URL + "stories260K/tok512.bin?download=true"
)
DEFAULT_TOKENIZER_15M_URL = (
    "https://raw.githubusercontent.com/karpathy/llama2.c/master/"
    "tokenizer.bin"
)


ALLOWED_DOWNLOAD_SCHEMES = ("https",)


def download(url: str, destination: Path, expected_sha256: str = "") -> str:
    """Download over HTTPS only, atomically, and verify a pinned hash if given."""
    from urllib.parse import urlparse

    scheme = urlparse(url).scheme.lower()
    if scheme not in ALLOWED_DOWNLOAD_SCHEMES:
        raise ValueError(
            f"refusing to download with scheme {scheme!r}; "
            f"only {', '.join(ALLOWED_DOWNLOAD_SCHEMES)} is allowed"
        )
    if expected_sha256:
        expected = expected_sha256.strip().lower()
        if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
            raise ValueError("expected SHA-256 is not a 64-character hex string")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    digest = hashlib.sha256()
    try:
        # Scheme is validated against ALLOWED_DOWNLOAD_SCHEMES immediately
        # above, and the final URL scheme is rechecked after redirects.
        with urllib.request.urlopen(url, timeout=60) as response:  # nosec B310
            if urlparse(response.geturl()).scheme.lower() not in ALLOWED_DOWNLOAD_SCHEMES:
                raise ValueError("redirect left the allowed HTTPS scheme")
            with temporary.open("wb") as output:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    output.write(chunk)
                    digest.update(chunk)
        digest_value = digest.hexdigest()
        if expected_sha256 and digest_value != expected_sha256.strip().lower():
            raise ValueError(
                f"SHA-256 mismatch for {url}: "
                f"expected {expected_sha256.strip().lower()}, got {digest_value}"
            )
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return digest_value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--model-size", choices=("stories260K", "stories15M"),
                        default="stories260K")
    parser.add_argument("--model-url", default=None)
    parser.add_argument("--tokenizer-url", default=None)
    parser.add_argument("--model-sha256", default="",
                        help="pin the expected model SHA-256 (verified after download)")
    parser.add_argument("--tokenizer-sha256", default="",
                        help="pin the expected tokenizer SHA-256 (verified after download)")
    args = parser.parse_args()

    model_path = args.output_dir / f"{args.model_size}.bin"
    tokenizer_path = args.output_dir / "tokenizer.bin"
    model_url = args.model_url
    tokenizer_url = args.tokenizer_url
    if model_url is None:
        if args.model_size == "stories260K":
            model_url = (DEFAULT_MODEL_BASE_URL +
                         "stories260K/stories260K.bin?download=true")
        else:
            model_url = (DEFAULT_MODEL_BASE_URL +
                         "stories15M.bin?download=true")
    if tokenizer_url is None:
        tokenizer_url = (DEFAULT_TOKENIZER_260K_URL
                         if args.model_size == "stories260K"
                         else DEFAULT_TOKENIZER_15M_URL)
    try:
        model_sha256 = download(model_url, model_path, args.model_sha256)
        tokenizer_sha256 = download(tokenizer_url, tokenizer_path,
                                    args.tokenizer_sha256)
    except (OSError, urllib.error.URLError) as error:
        print(f"error: model download failed: {error}", file=sys.stderr)
        return 1

    manifest = {
        "format": "llama2.c-checkpoint",
        "model": model_path.name,
        "tokenizer": tokenizer_path.name,
        "model_url": model_url,
        "tokenizer_url": tokenizer_url,
        "model_sha256": model_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "execution_target": "ai-os-kernel",
        "status": "downloaded; ready for kernel packaging and LLM ISO boot",
    }
    manifest_path = args.output_dir / f"{args.model_size}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Downloaded {model_path} ({model_path.stat().st_size} bytes)")
    print(f"Downloaded {tokenizer_path} ({tokenizer_path.stat().st_size} bytes)")
    print(f"Wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
