"""
End-to-end guided tour of a modern frontier Byte-Level BPE tokenizer.

Run with:
    uv run python examples/tour.py
"""

from __future__ import annotations

from frontier_tokenizer import (
    FrontierTokenizer,
    compile_pattern,
    evaluate_tokenizer,
    format_token_pieces,
    get_realistic_corpus,
    train_bpe,
    train_bpe_naive,
)

DEMO_CORPUS = get_realistic_corpus(repeat=4)


def main() -> None:
    print("=== 1. Pre-tokenization: GPT-2 vs cl100k vs o200k ===")
    sample = "camelCaseVar 1234567 I've 🦀!"
    for name in ("gpt2", "cl100k", "o200k"):
        _, pat = compile_pattern(name)
        print(f"  {name:7s} -> {pat.findall(sample)}")

    print("\n=== 2. Fast Indexed BPE vs Naive Reference BPE ===")
    fast_res = train_bpe(DEMO_CORPUS, vocab_size=1024, pattern="o200k", min_frequency=2)
    naive_res = train_bpe_naive(DEMO_CORPUS, vocab_size=1024, pattern="o200k", min_frequency=2)
    assert fast_res.merges == naive_res.merges
    print(f"  Unique chunks : {fast_res.unique_chunks} (from {fast_res.total_chunks} total)")
    print(f"  Total bytes   : {fast_res.total_bytes:,}")
    print(f"  Merges exact? : {fast_res.merges == naive_res.merges}")
    print(f"  Fast trainer  : {fast_res.elapsed_seconds * 1000:.2f} ms")
    print(f"  Naive trainer : {naive_res.elapsed_seconds * 1000:.2f} ms")

    print("\n=== 3. Special Tokens, Tensor-Core Padding, and Encoding ===")
    tok = FrontierTokenizer(
        fast_res.merges,
        pattern="o200k",
        special_tokens={"<|endoftext|>": 1024, "<|im_start|>": 1025, "<|im_end|>": 1026},
    )
    print(f"  Base vocab size   : {tok.base_vocab_size}")
    print(f"  Total vocab size  : {tok.vocab_size}")
    print(f"  Padded (mult 64)  : {tok.padded_vocab_size(64)}")

    prompt = "<|im_start|>user\ncamelCaseVar 12345 🦀<|im_end|>"
    ids = tok.encode(prompt, allowed_special="all")
    pieces = format_token_pieces(tok, prompt)
    print(f"  Encoded IDs ({len(ids)}): {ids}")
    print("  Token boundaries  :", " ".join(f"[{tid}:{p!r}]" for tid, p in pieces))

    print("\n=== 4. Streaming UTF-8 Decoding (Handling Split Emojis) ===")
    stream = tok.streaming_decoder()
    streamed_steps = [stream.push(tid) for tid in ids]
    streamed_steps.append(stream.flush())
    print("  Step outputs:", streamed_steps)
    print("  Reassembled :", repr("".join(streamed_steps)))

    print("\n=== 5. Compression & Quality Metrics ===")
    eval_text = (
        "Modern frontier tokenizers compress Python code like def attention(query, key) "
        "and camelCase identifiers cleanly, with lossless UTF-8 support 🦀!"
    )
    m = evaluate_tokenizer(tok, eval_text)
    print(f"  Bytes/token       : {m.bytes_per_token:.2f}")
    print(f"  Chars/token       : {m.chars_per_token:.2f}")
    print(f"  Fertility         : {m.fertility:.2f} tokens/word")
    print(f"  Byte fallback     : {m.byte_fallback_rate * 100:.1f}%")
    print(f"  Round-trip exact? : {m.round_trip_exact}")


if __name__ == "__main__":
    main()
