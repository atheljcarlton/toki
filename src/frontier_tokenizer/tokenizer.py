"""
Frontier Byte-Level BPE Tokenizer.

Combines:
- Unicode-aware regex pre-tokenization (``o200k``, ``cl100k``, ``gpt2``, or custom)
- Lossless raw UTF-8 byte fallback (no ``<unk>`` token ever)
- O(n log n) min-heap rank-ordered BPE encoding with bounded LRU chunk cache
- Prompt-injection-safe special token handling (``allowed_special`` / ``disallowed_special``)
- Self-contained JSON serialization & incremental streaming UTF-8 decoding
"""

from __future__ import annotations

import base64
import heapq
import json
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Iterable, Literal

import regex

from frontier_tokenizer.patterns import compile_pattern
from frontier_tokenizer.streaming import StreamingDecoder
from frontier_tokenizer.trainer import BASE_VOCAB_SIZE, TrainingResult, train_bpe

SpecialMode = Literal["all", "none", "none_raise"]


@dataclass(frozen=True)
class EncodeStepEvent:
    """Snapshot of a single min-heap BPE merge step inside a chunk."""

    step: int
    merged_pair: tuple[int, int] | None
    new_id: int | None
    sequence: tuple[int, ...]
    candidate_ranks: tuple[tuple[int, tuple[int, int]], ...]


def _collect_live_sequence(ids: list[int], next_idx: list[int]) -> tuple[int, ...]:
    out: list[int] = []
    cur = 0
    while cur != -1:
        out.append(ids[cur])
        cur = next_idx[cur]
    return tuple(out)


def _collect_candidates(
    seq: tuple[int, ...], pair_ranks: dict[tuple[int, int], int]
) -> tuple[tuple[int, tuple[int, int]], ...]:
    found: list[tuple[int, tuple[int, int]]] = []
    for i in range(len(seq) - 1):
        pair = (seq[i], seq[i + 1])
        rank = pair_ranks.get(pair)
        if rank is not None:
            found.append((rank, pair))
    found.sort(key=lambda item: item[0])
    return tuple(found)


class FrontierTokenizer:
    """Modern Byte-Level BPE tokenizer modeled on frontier LLM architectures."""

    def __init__(
        self,
        merges: Iterable[tuple[tuple[int, int], int]] | Iterable[tuple[int, int]],
        *,
        pattern: str = "o200k",
        special_tokens: dict[str, int] | None = None,
        cache_size: int = 65_536,
    ) -> None:
        self.pattern_str, self._compiled_pattern = compile_pattern(pattern)
        self._cache_size = max(0, cache_size)
        self._chunk_cache: OrderedDict[bytes, tuple[int, ...]] = OrderedDict()

        # Build base 0..255 byte vocabulary.
        id_to_bytes: list[bytes] = [bytes([b]) for b in range(BASE_VOCAB_SIZE)]
        token_to_id: dict[bytes, int] = {bytes([b]): b for b in range(BASE_VOCAB_SIZE)}
        pair_ranks: dict[tuple[int, int], int] = {}
        normalized_merges: list[tuple[tuple[int, int], int]] = []

        for idx, item in enumerate(merges):
            expected_id = BASE_VOCAB_SIZE + idx
            if isinstance(item[0], tuple):
                pair, new_id = item  # type: ignore[misc]
                if new_id != expected_id:
                    raise ValueError(
                        f"Merge {idx} expected new_id={expected_id}, got {new_id}"
                    )
            else:
                pair = item  # type: ignore[assignment]
                new_id = expected_id

            left_id, right_id = pair
            if not (0 <= left_id < new_id and 0 <= right_id < new_id):
                raise ValueError(
                    f"Invalid merge pair {pair} for new_id={new_id}: "
                    "parent IDs must precede child ID"
                )

            merged_bytes = id_to_bytes[left_id] + id_to_bytes[right_id]
            id_to_bytes.append(merged_bytes)
            token_to_id[merged_bytes] = new_id
            pair_ranks[(left_id, right_id)] = new_id
            normalized_merges.append(((left_id, right_id), new_id))

        self._id_to_bytes: list[bytes] = id_to_bytes
        self._token_to_id: dict[bytes, int] = token_to_id
        self._pair_ranks: dict[tuple[int, int], int] = pair_ranks
        self._merges: list[tuple[tuple[int, int], int]] = normalized_merges
        self._base_vocab_size: int = len(id_to_bytes)

        # Validate and register special tokens (out-of-band control tokens).
        self._special_tokens: dict[str, int] = {}
        self._special_id_to_str: dict[int, str] = {}
        if special_tokens:
            self.register_special_tokens(special_tokens)

    # ------------------------------------------------------------------
    # Construction & Persistence
    # ------------------------------------------------------------------

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        *,
        vocab_size: int = 1024,
        pattern: str = "o200k",
        min_frequency: int = 2,
        special_tokens: Iterable[str] | dict[str, int] | None = None,
        cache_size: int = 65_536,
    ) -> tuple[FrontierTokenizer, TrainingResult]:
        """
        Train a ``FrontierTokenizer`` from an iterable of strings.

        If ``special_tokens`` is given as an iterable of names (e.g.
        ``["<|endoftext|>", "<|im_start|>", "<|im_end|>"]``), they are assigned
        sequential IDs immediately after the learned BPE vocabulary.
        """
        result = train_bpe(
            texts,
            vocab_size=vocab_size,
            pattern=pattern,
            min_frequency=min_frequency,
        )
        special_map: dict[str, int] | None = None
        if isinstance(special_tokens, dict):
            special_map = dict(special_tokens)
        elif special_tokens is not None:
            start_id = result.vocab_size
            special_map = {
                tok: start_id + i for i, tok in enumerate(special_tokens)
            }

        tok = cls(
            result.merges,
            pattern=result.pattern,
            special_tokens=special_map,
            cache_size=cache_size,
        )
        return tok, result

    def register_special_tokens(self, special_tokens: dict[str, int]) -> None:
        """Register control tokens with explicit IDs outside the byte/merge range."""
        for tok, tid in special_tokens.items():
            if not tok:
                raise ValueError("Special token string cannot be empty")
            if tid < self._base_vocab_size:
                raise ValueError(
                    f"Special token {tok!r} ID {tid} collides with BPE vocab "
                    f"(0..{self._base_vocab_size - 1})"
                )
            existing_tok = self._special_id_to_str.get(tid)
            if existing_tok is not None and existing_tok != tok:
                raise ValueError(
                    f"Special token ID {tid} already assigned to {existing_tok!r}"
                )
            self._special_tokens[tok] = tid
            self._special_id_to_str[tid] = tok

    def save(self, path: str | Path) -> None:
        """
        Save tokenizer definition to a self-contained JSON file.

        Stores the pre-tokenization pattern, ordered BPE merges, special tokens,
        and base64-encoded vocabulary preview for inspectability.
        """
        payload = {
            "format": "frontier-bpe-v1",
            "pattern": self.pattern_str,
            "base_vocab_size": self._base_vocab_size,
            "vocab_size": self.vocab_size,
            "special_tokens": self._special_tokens,
            "merges": [[a, b] for (a, b), _ in self._merges],
            "vocab_b64": {
                str(tid): base64.b64encode(raw).decode("ascii")
                for tid, raw in enumerate(self._id_to_bytes)
            },
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        cache_size: int = 65_536,
    ) -> FrontierTokenizer:
        """Load a tokenizer previously saved with ``save()``."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "frontier-bpe-v1":
            raise ValueError(f"Unsupported tokenizer format: {payload.get('format')!r}")
        merges = [(int(a), int(b)) for a, b in payload["merges"]]
        special_tokens = {
            str(k): int(v) for k, v in payload.get("special_tokens", {}).items()
        }
        return cls(
            merges,
            pattern=payload["pattern"],
            special_tokens=special_tokens or None,
            cache_size=cache_size,
        )

    # ------------------------------------------------------------------
    # Properties & Introspection
    # ------------------------------------------------------------------

    @property
    def base_vocab_size(self) -> int:
        """Number of byte + merged BPE tokens (excluding special tokens)."""
        return self._base_vocab_size

    @property
    def vocab_size(self) -> int:
        """Total vocabulary size (maximum token ID + 1, or base + specials)."""
        if not self._special_id_to_str:
            return self._base_vocab_size
        return max(self._base_vocab_size, max(self._special_id_to_str) + 1)

    @property
    def special_tokens(self) -> dict[str, int]:
        return dict(self._special_tokens)

    @property
    def merges(self) -> list[tuple[tuple[int, int], int]]:
        return list(self._merges)

    def padded_vocab_size(self, multiple: int = 64) -> int:
        """
        Return ``vocab_size`` rounded up to a hardware-friendly multiple.

        Frontier models (e.g. Llama 3's 128,256 = 128,000 + 256, or GPT-4o's
        200,019 padded to a multiple of 64/128) align the embedding/LM-head
        matrix dimensions for GPU Tensor Core efficiency.
        """
        if multiple <= 1:
            return self.vocab_size
        return ((self.vocab_size + multiple - 1) // multiple) * multiple

    def is_special_id(self, token_id: int) -> bool:
        return token_id in self._special_id_to_str

    def special_id_to_str(self, token_id: int) -> str:
        return self._special_id_to_str[token_id]

    def decode_single_bytes(self, token_id: int) -> bytes:
        """Return the raw UTF-8 byte sequence for a non-special token ID."""
        if not (0 <= token_id < self._base_vocab_size):
            raise KeyError(f"Unknown non-special token ID: {token_id}")
        return self._id_to_bytes[token_id]

    # ------------------------------------------------------------------
    # Encoding & Decoding
    # ------------------------------------------------------------------

    def _bpe_encode_chunk(self, chunk: bytes) -> tuple[int, ...]:
        """
        Encode a single pre-tokenized byte chunk using O(n log n) min-heap BPE.
        """
        if not chunk:
            return ()
        if len(chunk) == 1:
            return (chunk[0],)

        cached = self._chunk_cache.get(chunk)
        if cached is not None:
            self._chunk_cache.move_to_end(chunk)
            return cached

        direct_id = self._token_to_id.get(chunk)
        if direct_id is not None:
            res = (direct_id,)
            self._cache_put(chunk, res)
            return res

        res = self._run_bpe_heap(list(chunk), trace=None)
        self._cache_put(chunk, res)
        return res

    def trace_encode_chunk(
        self, chunk: bytes
    ) -> tuple[tuple[int, ...], list[EncodeStepEvent]]:
        """
        Encode ``chunk`` while recording every min-heap merge step for inspection.

        Bypasses the cache and whole-chunk shortcut so the full bottom-up merge
        order is visible even for chunks already in the vocabulary.
        """
        if not chunk:
            return (), []
        trace: list[EncodeStepEvent] = []
        res = self._run_bpe_heap(list(chunk), trace=trace)
        return res, trace

    def _run_bpe_heap(
        self,
        ids: list[int],
        *,
        trace: list[EncodeStepEvent] | None,
    ) -> tuple[int, ...]:
        n = len(ids)
        if n == 1:
            seq = (ids[0],)
            if trace is not None:
                trace.append(
                    EncodeStepEvent(
                        step=0,
                        merged_pair=None,
                        new_id=None,
                        sequence=seq,
                        candidate_ranks=(),
                    )
                )
            return seq

        prev_idx = [i - 1 for i in range(n)]
        next_idx = [i + 1 if i + 1 < n else -1 for i in range(n)]
        alive = [True] * n

        pair_ranks = self._pair_ranks
        if trace is not None:
            init_seq = tuple(ids)
            trace.append(
                EncodeStepEvent(
                    step=0,
                    merged_pair=None,
                    new_id=None,
                    sequence=init_seq,
                    candidate_ranks=_collect_candidates(init_seq, pair_ranks),
                )
            )

        heap: list[tuple[int, int, int, int]] = []
        for i in range(n - 1):
            rank = pair_ranks.get((ids[i], ids[i + 1]))
            if rank is not None:
                heapq.heappush(heap, (rank, i, ids[i], ids[i + 1]))

        merge_step = 0
        while heap:
            rank, i, exp_left, exp_right = heapq.heappop(heap)
            if not alive[i]:
                continue
            j = next_idx[i]
            if j == -1 or not alive[j]:
                continue
            if ids[i] != exp_left or ids[j] != exp_right:
                continue

            # Merge node j into node i.
            ids[i] = rank
            alive[j] = False
            right = next_idx[j]
            next_idx[i] = right
            if right != -1:
                prev_idx[right] = i

            left = prev_idx[i]
            if left != -1:
                left_rank = pair_ranks.get((ids[left], rank))
                if left_rank is not None:
                    heapq.heappush(heap, (left_rank, left, ids[left], rank))
            if right != -1:
                right_rank = pair_ranks.get((rank, ids[right]))
                if right_rank is not None:
                    heapq.heappush(heap, (right_rank, i, rank, ids[right]))

            if trace is not None:
                merge_step += 1
                seq = _collect_live_sequence(ids, next_idx)
                trace.append(
                    EncodeStepEvent(
                        step=merge_step,
                        merged_pair=(exp_left, exp_right),
                        new_id=rank,
                        sequence=seq,
                        candidate_ranks=_collect_candidates(seq, pair_ranks),
                    )
                )

        return _collect_live_sequence(ids, next_idx)

    def _cache_put(self, chunk: bytes, encoded: tuple[int, ...]) -> None:
        if self._cache_size <= 0:
            return
        self._chunk_cache[chunk] = encoded
        if len(self._chunk_cache) > self._cache_size:
            self._chunk_cache.popitem(last=False)

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode text ignoring special tokens (treats everything as literal text)."""
        ids: list[int] = []
        for match in self._compiled_pattern.finditer(text):
            chunk_bytes = match.group(0).encode("utf-8")
            ids.extend(self._bpe_encode_chunk(chunk_bytes))
        return ids

    def encode(
        self,
        text: str,
        *,
        allowed_special: SpecialMode | Collection[str] = "none_raise",
        disallowed_special: SpecialMode | Collection[str] = "all",
    ) -> list[int]:
        """
        Encode ``text`` into token IDs with explicit special-token security rules.

        Defaults match ``tiktoken``: if untrusted input contains a registered
        special token like ``"<|im_end|>"``, raise ``ValueError`` rather than
        silently injecting a control token or changing semantics.
        """
        if not self._special_tokens:
            return self.encode_ordinary(text)

        if allowed_special == "all":
            allowed = set(self._special_tokens)
        elif allowed_special in ("none", "none_raise"):
            allowed = set()
        else:
            allowed = set(allowed_special) & set(self._special_tokens)

        if disallowed_special == "all":
            disallowed = set(self._special_tokens) - allowed
        elif disallowed_special in ("none", "none_raise"):
            disallowed = set()
        else:
            disallowed = set(disallowed_special) - allowed

        if disallowed:
            disallowed_re = self._compile_special_regex(disallowed)
            bad = disallowed_re.search(text)
            if bad is not None:
                raise ValueError(
                    f"Encountered disallowed special token {bad.group(0)!r} in text. "
                    "Pass allowed_special='all' (or include the token) if intentional, "
                    "or disallowed_special='none' to encode it as ordinary text."
                )

        if not allowed:
            return self.encode_ordinary(text)

        special_re = self._compile_special_regex(allowed)
        ids: list[int] = []
        pos = 0
        for match in special_re.finditer(text):
            if match.start() > pos:
                ids.extend(self.encode_ordinary(text[pos : match.start()]))
            ids.append(self._special_tokens[match.group(0)])
            pos = match.end()
        if pos < len(text):
            ids.extend(self.encode_ordinary(text[pos:]))
        return ids

    def encode_batch(
        self,
        texts: Iterable[str],
        *,
        allowed_special: SpecialMode | Collection[str] = "none_raise",
        disallowed_special: SpecialMode | Collection[str] = "all",
    ) -> list[list[int]]:
        """Encode multiple texts sequentially, reusing the chunk LRU cache."""
        return [
            self.encode(
                t,
                allowed_special=allowed_special,
                disallowed_special=disallowed_special,
            )
            for t in texts
        ]

    def decode(
        self,
        ids: Iterable[int],
        *,
        skip_special_tokens: bool = False,
        errors: str = "replace",
    ) -> str:
        """
        Decode a sequence of token IDs back into a Python string.

        Adjacent byte fragments are concatenated *before* UTF-8 decoding so
        multi-byte characters split across tokens reassemble cleanly.
        """
        parts: list[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                parts.append(bytes(byte_buf).decode("utf-8", errors=errors))
                byte_buf.clear()

        for tid in ids:
            special = self._special_id_to_str.get(tid)
            if special is not None:
                flush_bytes()
                if not skip_special_tokens:
                    parts.append(special)
            else:
                byte_buf.extend(self.decode_single_bytes(tid))

        flush_bytes()
        return "".join(parts)

    def streaming_decoder(
        self,
        *,
        skip_special_tokens: bool = False,
        errors: str = "replace",
    ) -> StreamingDecoder:
        """Create an incremental UTF-8 decoder for token-by-token streaming."""
        return StreamingDecoder(
            self,
            skip_special_tokens=skip_special_tokens,
            errors=errors,
        )

    @staticmethod
    def _compile_special_regex(tokens: Collection[str]) -> re.Pattern[str]:
        # Longest-first prevents "<|end|>" from shadowing "<|endoftext|>".
        ordered = sorted(tokens, key=len, reverse=True)
        return re.compile("|".join(re.escape(t) for t in ordered))
