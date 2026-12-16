"""
Streaming UTF-8 decoder for token-by-token LLM generation.

Why streaming needs an incremental UTF-8 decoder
------------------------------------------------
A byte-level BPE tokenizer can split a multi-byte UTF-8 character across two or
more tokens (for example, a 4-byte emoji like ``🦀`` = ``F0 9F A6 80`` might be
emitted as token ``[F0 9F]`` followed by token ``[A6 80]``).

If a server naively calls ``token_bytes.decode("utf-8", errors="replace")`` on
each token independently, it emits broken replacement characters ```` instead
of ``🦀``. A real frontier serving stack keeps an incremental UTF-8 state
machine that buffers incomplete trailing byte sequences until the remaining
continuation bytes arrive.
"""

from __future__ import annotations

import codecs
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from frontier_tokenizer.tokenizer import FrontierTokenizer


class StreamingDecoder:
    """Incrementally decodes token IDs into valid UTF-8 text chunks."""

    def __init__(
        self,
        tokenizer: FrontierTokenizer,
        *,
        skip_special_tokens: bool = False,
        errors: str = "replace",
    ) -> None:
        self._tokenizer = tokenizer
        self._skip_special_tokens = skip_special_tokens
        self._errors = errors
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors=errors)

    def push(self, token_id: int) -> str:
        """
        Feed one generated token ID and return any newly completed text.

        Returns ``""`` when the token only contains leading bytes of an
        incomplete multi-byte UTF-8 character.
        """
        if self._tokenizer.is_special_id(token_id):
            # Flush any dangling invalid byte sequence before emitting a special token.
            flushed = self._decoder.decode(b"", final=True)
            self._decoder.reset()
            if self._skip_special_tokens:
                return flushed
            return flushed + self._tokenizer.special_id_to_str(token_id)

        raw = self._tokenizer.decode_single_bytes(token_id)
        return self._decoder.decode(raw, final=False)

    def flush(self) -> str:
        """Flush any incomplete trailing bytes at end-of-stream."""
        out = self._decoder.decode(b"", final=True)
        self._decoder.reset()
        return out
