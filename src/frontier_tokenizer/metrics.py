"""
Evaluation and diagnostic tools for tokenizer quality.

Frontier teams evaluate tokenizers before pre-training on:
- **Bytes per token** (and chars per token): higher = longer effective context window
  and faster autoregressive decoding per wall-clock token.
- **Fertility** (tokens per whitespace-delimited word): lower = less fragmentation.
- **Byte fallback rate**: fraction of emitted tokens that are raw single bytes (< 256).
- **Round-trip fidelity**: ``decode(encode(x)) == x`` across multilingual text & code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from frontier_tokenizer.tokenizer import FrontierTokenizer


@dataclass(frozen=True)
class TokenizerMetrics:
    """Compression and fragmentation metrics on an evaluation text."""

    num_chars: int
    num_bytes: int
    num_tokens: int
    num_words: int
    bytes_per_token: float
    chars_per_token: float
    fertility: float
    byte_fallback_rate: float
    round_trip_exact: bool


def evaluate_tokenizer(tokenizer: FrontierTokenizer, text: str) -> TokenizerMetrics:
    """Compute compression, fertility, and round-trip metrics on ``text``."""
    ids = tokenizer.encode(text, allowed_special="none")
    decoded = tokenizer.decode(ids)
    num_bytes = len(text.encode("utf-8"))
    num_chars = len(text)
    num_tokens = len(ids)
    num_words = max(1, len(text.split()))
    raw_byte_tokens = sum(1 for tid in ids if tid < 256)

    return TokenizerMetrics(
        num_chars=num_chars,
        num_bytes=num_bytes,
        num_tokens=num_tokens,
        num_words=num_words,
        bytes_per_token=(num_bytes / num_tokens) if num_tokens else 0.0,
        chars_per_token=(num_chars / num_tokens) if num_tokens else 0.0,
        fertility=(num_tokens / num_words) if num_words else 0.0,
        byte_fallback_rate=(raw_byte_tokens / num_tokens) if num_tokens else 0.0,
        round_trip_exact=(decoded == text),
    )


def format_token_pieces(tokenizer: FrontierTokenizer, text: str) -> list[tuple[int, str]]:
    """
    Return ``[(token_id, display_piece), ...]`` for inspecting token boundaries.
    """
    ids = tokenizer.encode(text, allowed_special="all")
    pieces: list[tuple[int, str]] = []
    for tid in ids:
        if tokenizer.is_special_id(tid):
            pieces.append((tid, tokenizer.special_id_to_str(tid)))
        else:
            raw = tokenizer.decode_single_bytes(tid)
            try:
                text_piece = raw.decode("utf-8")
            except UnicodeDecodeError:
                text_piece = "<bytes:" + raw.hex() + ">"
            pieces.append((tid, text_piece))
    return pieces
