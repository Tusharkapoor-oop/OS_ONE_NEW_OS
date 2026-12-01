#!/usr/bin/env python3
"""Export small, source-bound llama2.c golden fixtures for the native runtime.

This is test tooling only. It compiles the supplied upstream run.c out of tree,
then records exact BPE ids and full FP32 logits for deterministic greedy steps.
No reference implementation or host inference code enters the kernel image.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.package_tinystories import checksum, parse_model, parse_tokenizer

BRIDGE = r'''
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#define main llama2_upstream_main
#include "llama2-run.c"
#undef main

static uint32_t fnv(const unsigned char *data, size_t size) {
    uint32_t value = 2166136261u;
    for (size_t i = 0; i < size; ++i) value = (value ^ data[i]) * 16777619u;
    return value;
}

static void put_u32(FILE *out, uint32_t value) { fwrite(&value, 4, 1, out); }

int main(int argc, char **argv) {
    static const char *prompts[] = {
        "Once upon a time", "The little girl", "hello, world!", "\xc3\xa9",
        "\xf0\x9f\x98\x80", ""
    };
    if (argc != 5) return 2;
    FILE *model_file = fopen(argv[1], "rb");
    FILE *tokenizer_file = fopen(argv[2], "rb");
    FILE *out = fopen(argv[4], "wb");
    if (!model_file || !tokenizer_file || !out) return 3;
    fseek(model_file, 0, SEEK_END);
    long model_size = ftell(model_file);
    fseek(model_file, 0, SEEK_SET);
    unsigned char *model_data = malloc((size_t)model_size);
    fread(model_data, 1, (size_t)model_size, model_file);
    fclose(model_file);
    fseek(tokenizer_file, 0, SEEK_END);
    long tokenizer_size = ftell(tokenizer_file);
    fseek(tokenizer_file, 0, SEEK_SET);
    unsigned char *tokenizer_data = malloc((size_t)tokenizer_size);
    fread(tokenizer_data, 1, (size_t)tokenizer_size, tokenizer_file);
    fclose(tokenizer_file);

    Transformer transformer;
    Tokenizer tokenizer;
    build_transformer(&transformer, argv[1]);
    build_tokenizer(&tokenizer, argv[2], transformer.config.vocab_size);
    int prompt_ids[512];
    int prompt_count = 0;
    encode(&tokenizer, (char *)prompts[0], 1, 0, prompt_ids, &prompt_count);
    int steps = prompt_count + atoi(argv[3]);
    if (steps < 1 || steps > 32 || steps > transformer.config.seq_len) return 4;

    put_u32(out, 0x31474d4cu); /* LLMG, version 1 */
    put_u32(out, 1);
    put_u32(out, (uint32_t)transformer.config.vocab_size);
    put_u32(out, sizeof(prompts) / sizeof(prompts[0]));
    put_u32(out, (uint32_t)steps);
    put_u32(out, fnv(model_data + 28, (size_t)model_size - 28));
    put_u32(out, fnv(tokenizer_data + 4, (size_t)tokenizer_size - 4));
    put_u32(out, 0);
    for (unsigned int p = 0; p < sizeof(prompts) / sizeof(prompts[0]); ++p) {
        int ids[512], count = 0;
        encode(&tokenizer, (char *)prompts[p], 1, 0, ids, &count);
        uint32_t bytes = (uint32_t)strlen(prompts[p]);
        put_u32(out, bytes);
        put_u32(out, (uint32_t)count);
        fwrite(prompts[p], 1, bytes, out);
        fwrite(ids, sizeof(int), (size_t)count, out);
    }
    int token = prompt_ids[0];
    for (int pos = 0; pos < steps; ++pos) {
        float *logits = forward(&transformer, token, pos);
        int next = pos < prompt_count - 1 ? prompt_ids[pos + 1]
                                         : sample_argmax(logits, transformer.config.vocab_size);
        put_u32(out, (uint32_t)token);
        put_u32(out, (uint32_t)pos);
        put_u32(out, (uint32_t)next);
        put_u32(out, pos < prompt_count - 1 ? 1u : 0u);
        fwrite(logits, sizeof(float), (size_t)transformer.config.vocab_size, out);
        token = next;
    }
    fclose(out);
    free(model_data);
    free(tokenizer_data);
    free_transformer(&transformer);
    free_tokenizer(&tokenizer);
    return 0;
}
'''


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--reference-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--cc", default="cc")
    args = parser.parse_args()
    model_data = args.checkpoint.read_bytes()
    model = parse_model(model_data)
    tokenizer_data = args.tokenizer.read_bytes()
    parse_tokenizer(tokenizer_data, model["vocab_size"])
    if not 1 <= args.steps <= 24:
        raise ValueError("steps must be in 1..24")
    with tempfile.TemporaryDirectory(prefix="llm-golden-") as directory:
        work = Path(directory)
        bridge = work / "golden_bridge.c"
        executable = work / "golden_bridge"
        bridge.write_text(BRIDGE)
        subprocess.run([
            args.cc, "-std=gnu11", "-O2", "-ffp-contract=off",
            "-I", str(args.reference_source.resolve().parent),
            str(bridge), "-lm", "-o", str(executable),
        ], check=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            str(executable), str(args.checkpoint.resolve()),
            str(args.tokenizer.resolve()), str(args.steps), str(args.output.resolve()),
        ], check=True)
    provenance = {
        "fixture": str(args.output),
        "checkpoint_sha256": hashlib.sha256(model_data).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(tokenizer_data).hexdigest(),
        "reference_source_sha256": hashlib.sha256(args.reference_source.read_bytes()).hexdigest(),
        "reference": "llama2.c run.c; encode(..., bos=1, eos=0), forward, greedy argmax",
        "model_payload_fnv1a": checksum(model_data[28:]),
        "tokenizer_records_fnv1a": checksum(tokenizer_data[4:]),
        "generated_tokens": args.steps,
    }
    print(json.dumps(provenance, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
