"""
Visual step-by-step BPE corpus-counting & re-tokenization engine.

Models the exact 4-phase pedagogical cycle of each BPE round on a human-readable
corpus so every transition can be watched live:
  1. ``scan``   — walk chunk-by-chunk across the tokenized corpus, incrementing
                  adjacent pair counts in a live histogram
  2. ``select`` — all adjacencies counted; highlight the highest-frequency pair green
  3. ``mint``   — add the winning pair as a new token ID into the vocabulary
  4. ``apply``  — re-tokenize the training corpus in-place with the new token ID
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

from frontier_tokenizer.live_session import (
    LiveMergeEvent,
    LiveTokenization,
    LiveTokenPiece,
    PairStat,
    _repr_bytes,
)
from frontier_tokenizer.patterns import compile_pattern
from frontier_tokenizer.tokenizer import FrontierTokenizer
from frontier_tokenizer.trainer import BASE_VOCAB_SIZE

VisualPhase = Literal["scan", "select", "mint", "apply"]

DEFAULT_VISUAL_CORPUS: tuple[str, ...] = (
    "the quick brown fox jumps over the lazy dog",
    "the modern tokenizer turns text into tokens",
    "modern implementation of attention and tokenization",
    "def attention(query, key, value): return query @ key",
    "low lower lowest newest newer implementation",
    "the function returns the token list for the text",
)


@dataclass(frozen=True)
class CorpusChunkView:
    """Renderable snapshot of one pre-tokenized chunk in the training corpus."""

    chunk_index: int
    line_index: int
    is_scanning: bool
    is_touched: bool
    tokens: list[LiveTokenPiece]


class VisualCountSession:
    """4-phase animated BPE training session over a visible training corpus."""

    def __init__(
        self,
        corpus: list[str] | None = None,
        *,
        pattern: str = "o200k",
        target_vocab_size: int = 330,
        min_frequency: int = 2,
    ) -> None:
        self.corpus_lines: list[str] = list(corpus) if corpus is not None else list(DEFAULT_VISUAL_CORPUS)
        self.pattern_name = pattern
        self.pattern_str, self._compiled_pattern = compile_pattern(pattern)
        self.target_vocab_size = max(BASE_VOCAB_SIZE + 1, target_vocab_size)
        self.min_frequency = min_frequency

        self.id_to_token: list[bytes] = []
        self.merges: list[tuple[tuple[int, int], int]] = []
        self.history: list[LiveMergeEvent] = []

        # Corpus state: list of chunks (each a list[int] of current token IDs) + line index
        self.chunks: list[list[int]] = []
        self.chunk_line_idx: list[int] = []

        # 4-phase state machine
        self.phase: VisualPhase = "scan"
        self.scan_chunk_idx: int = 0
        self.last_scanned_chunk: int = -1
        self.pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        self.last_deltas: dict[tuple[int, int], int] = {}
        self.winner_pair: tuple[int, int] | None = None
        self.winner_freq: int = 0
        self.minted_event: LiveMergeEvent | None = None
        self.touched_chunks: set[int] = set()
        self.finished: bool = False

        self._live_tok: FrontierTokenizer | None = None
        self._live_tok_merges_len: int = -1

        self.reset()

    def reset(self) -> None:
        """Reset vocabulary to 256 base bytes and corpus back to raw byte IDs."""
        self.id_to_token = [bytes([b]) for b in range(BASE_VOCAB_SIZE)]
        self.merges = []
        self.history = []
        self.chunks = []
        self.chunk_line_idx = []

        for line_idx, line in enumerate(self.corpus_lines):
            for match in self._compiled_pattern.finditer(line):
                raw = match.group(0).encode("utf-8")
                if raw:
                    self.chunks.append(list(raw))
                    self.chunk_line_idx.append(line_idx)

        self.phase = "scan"
        self.scan_chunk_idx = 0
        self.last_scanned_chunk = -1
        self.pair_counts = defaultdict(int)
        self.last_deltas = {}
        self.winner_pair = None
        self.winner_freq = 0
        self.minted_event = None
        self.touched_chunks = set()
        self.finished = False
        self._live_tok = None
        self._live_tok_merges_len = -1

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    @property
    def num_merges(self) -> int:
        return len(self.merges)

    def _scan_one_chunk(self) -> None:
        """Count adjacent pairs in ``chunks[scan_chunk_idx]`` into ``pair_counts``."""
        self.last_deltas = {}
        self.touched_chunks = set()
        if self.scan_chunk_idx < len(self.chunks):
            seq = self.chunks[self.scan_chunk_idx]
            deltas: dict[tuple[int, int], int] = defaultdict(int)
            for i in range(len(seq) - 1):
                pair = (seq[i], seq[i + 1])
                self.pair_counts[pair] += 1
                deltas[pair] += 1
            self.last_deltas = dict(deltas)
            self.last_scanned_chunk = self.scan_chunk_idx
            self.scan_chunk_idx += 1

        if self.scan_chunk_idx >= len(self.chunks):
            # All adjacencies processed: pick highest frequency pair (if above min_frequency).
            if not self.pair_counts:
                self.finished = True
                return
            best_pair, best_freq = min(self.pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            if best_freq < self.min_frequency or len(self.id_to_token) >= self.target_vocab_size:
                self.finished = True
                return
            self.winner_pair = best_pair
            self.winner_freq = best_freq
            self.phase = "select"

    def step_micro(self) -> VisualPhase:
        """
        Advance by one micro-step:
        - In ``scan``: count pairs in the next chunk (or transition to ``select``)
        - In ``select``: transition to ``mint`` (add winning token to vocab)
        - In ``mint``: transition to ``apply`` (re-tokenize corpus with new token)
        - In ``apply``: reset histogram and begin ``scan`` for the next round
        """
        if self.finished:
            return self.phase

        if self.phase == "scan":
            self._scan_one_chunk()
            return self.phase

        if self.phase == "select":
            assert self.winner_pair is not None
            a, b = self.winner_pair
            new_id = len(self.id_to_token)
            new_bytes = self.id_to_token[a] + self.id_to_token[b]
            self.id_to_token.append(new_bytes)
            self.merges.append((self.winner_pair, new_id))

            # Count how many chunks will be affected for event metadata.
            touched_cnt = sum(
                1
                for seq in self.chunks
                if any(seq[i] == a and seq[i + 1] == b for i in range(len(seq) - 1))
            )
            ev = LiveMergeEvent(
                step=len(self.merges),
                new_id=new_id,
                left_id=a,
                right_id=b,
                left_repr=_repr_bytes(self.id_to_token[a]),
                right_repr=_repr_bytes(self.id_to_token[b]),
                merged_repr=_repr_bytes(new_bytes),
                merged_hex=new_bytes.hex(" ").upper(),
                frequency=self.winner_freq,
                touched_words=touched_cnt,
            )
            self.history.append(ev)
            self.minted_event = ev
            self.phase = "mint"
            return self.phase

        if self.phase == "mint":
            assert self.winner_pair is not None and self.minted_event is not None
            a, b = self.winner_pair
            new_id = self.minted_event.new_id
            touched: set[int] = set()

            for c_idx, seq in enumerate(self.chunks):
                if len(seq) < 2:
                    continue
                merged: list[int] = []
                i = 0
                changed = False
                n = len(seq)
                while i < n:
                    if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                        merged.append(new_id)
                        i += 2
                        changed = True
                    else:
                        merged.append(seq[i])
                        i += 1
                if changed:
                    self.chunks[c_idx] = merged
                    touched.add(c_idx)

            self.touched_chunks = touched
            self.last_scanned_chunk = -1
            self.last_deltas = {}
            self.phase = "apply"
            return self.phase

        # self.phase == "apply": start fresh scan for the next merge round
        if len(self.id_to_token) >= self.target_vocab_size:
            self.finished = True
            return self.phase
        self.pair_counts = defaultdict(int)
        self.last_deltas = {}
        self.winner_pair = None
        self.winner_freq = 0
        self.minted_event = None
        self.touched_chunks = set()
        self.scan_chunk_idx = 0
        self.last_scanned_chunk = -1
        self.phase = "scan"
        self._scan_one_chunk()
        return self.phase

    def step_round(self) -> LiveMergeEvent | None:
        """Advance until the current merge round completes ``apply``."""
        if self.finished:
            return None
        start_len = len(self.merges)
        while not self.finished:
            self.step_micro()
            if self.phase == "apply" and len(self.merges) > start_len:
                return self.minted_event
        return self.history[-1] if len(self.history) > start_len else None

    def top_pair_stats(self, limit: int = 18) -> list[PairStat]:
        """Return current histogram bars sorted by count descending."""
        if not self.pair_counts:
            return []
        top = heapq.nlargest(
            limit,
            self.pair_counts.items(),
            key=lambda kv: (kv[1], (-kv[0][0], -kv[0][1])),
        )
        denom = max(1, sum(self.pair_counts.values()))
        stats: list[PairStat] = []
        for idx, ((a, b), cnt) in enumerate(top, start=1):
            la = self.id_to_token[a]
            rb = self.id_to_token[b]
            stats.append(
                PairStat(
                    rank=idx,
                    left_id=a,
                    right_id=b,
                    left_repr=_repr_bytes(la),
                    right_repr=_repr_bytes(rb),
                    merged_repr=_repr_bytes(la + rb),
                    count=cnt,
                    share_pct=(cnt / denom) * 100.0,
                    is_next_winner=(self.winner_pair == (a, b)),
                )
            )
        return stats

    def corpus_chunks_view(self) -> list[CorpusChunkView]:
        """Return all corpus chunks with their current live token pieces."""
        views: list[CorpusChunkView] = []
        for c_idx, seq in enumerate(self.chunks):
            pieces = [
                LiveTokenPiece(
                    id=tid,
                    repr=_repr_bytes(self.id_to_token[tid]),
                    hex=self.id_to_token[tid].hex(" ").upper(),
                    is_base=(tid < BASE_VOCAB_SIZE),
                )
                for tid in seq
            ]
            views.append(
                CorpusChunkView(
                    chunk_index=c_idx,
                    line_index=self.chunk_line_idx[c_idx],
                    is_scanning=(self.phase == "scan" and c_idx == self.last_scanned_chunk),
                    is_touched=(self.phase == "apply" and c_idx in self.touched_chunks),
                    tokens=pieces,
                )
            )
        return views

    def search_vocab(self, query: str = "", limit: int = 50) -> list[LiveMergeEvent]:
        q = query.strip().lower()
        if not q:
            return list(reversed(self.history[-limit:]))
        out: list[LiveMergeEvent] = []
        for ev in reversed(self.history):
            if q in ev.merged_repr.lower() or q == str(ev.new_id):
                out.append(ev)
                if len(out) >= limit:
                    break
        return out

    def tokenize_live(self, text: str) -> LiveTokenization:
        if self._live_tok is None or self._live_tok_merges_len != len(self.merges):
            self._live_tok = FrontierTokenizer(self.merges, pattern=self.pattern_name)
            self._live_tok_merges_len = len(self.merges)
        ids = self._live_tok.encode_ordinary(text)
        decoded = self._live_tok.decode(ids)
        num_bytes = len(text.encode("utf-8"))
        num_tokens = len(ids)
        raw_cnt = sum(1 for tid in ids if tid < BASE_VOCAB_SIZE)
        pieces = [
            LiveTokenPiece(
                id=tid,
                repr=_repr_bytes(self.id_to_token[tid]),
                hex=self.id_to_token[tid].hex(" ").upper(),
                is_base=(tid < BASE_VOCAB_SIZE),
            )
            for tid in ids
        ]
        return LiveTokenization(
            text=text,
            tokens=pieces,
            num_tokens=num_tokens,
            num_bytes=num_bytes,
            bytes_per_token=(num_bytes / num_tokens) if num_tokens else 0.0,
            byte_fallback_rate=(raw_cnt / num_tokens) if num_tokens else 0.0,
            round_trip_exact=(decoded == text),
        )
