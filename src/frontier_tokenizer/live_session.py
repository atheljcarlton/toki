"""
Incremental, pause-and-inspect BPE training session for large corpora.

Loads a pre-tokenized chunk-frequency table (or builds one from raw texts),
starts from scratch at the 256 raw UTF-8 bytes (IDs 0..255), and lets a UI
or script step through merges at any rate—peeking live adjacent-pair statistics,
watching winning pairs get added to the vocabulary, and tokenizing arbitrary
user input at any moment mid-training.
"""

from __future__ import annotations

import heapq
import pickle
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from frontier_tokenizer.corpus import default_data_dir, get_realistic_corpus
from frontier_tokenizer.patterns import compile_pattern
from frontier_tokenizer.tokenizer import FrontierTokenizer
from frontier_tokenizer.trainer import (
    BASE_VOCAB_SIZE,
    _apply_pair_merge,
    _pop_best_pair,
    _WordState,
)


def _repr_bytes(raw: bytes) -> str:
    try:
        return repr(raw.decode("utf-8"))
    except UnicodeDecodeError:
        return f"<0x{raw.hex()}>"


@dataclass(frozen=True)
class PairStat:
    """Live frequency statistic for an adjacent token pair."""

    rank: int
    left_id: int
    right_id: int
    left_repr: str
    right_repr: str
    merged_repr: str
    count: int
    share_pct: float
    is_next_winner: bool


@dataclass(frozen=True)
class LiveMergeEvent:
    """Summary of one completed BPE merge."""

    step: int
    new_id: int
    left_id: int
    right_id: int
    left_repr: str
    right_repr: str
    merged_repr: str
    merged_hex: str
    frequency: int
    touched_words: int


@dataclass(frozen=True)
class LiveTokenPiece:
    """Single token emitted by ``tokenize_live``."""

    id: int
    repr: str
    hex: str
    is_base: bool


@dataclass(frozen=True)
class LiveTokenization:
    """Result of tokenizing arbitrary text with the current partial vocabulary."""

    text: str
    tokens: list[LiveTokenPiece]
    num_tokens: int
    num_bytes: int
    bytes_per_token: float
    byte_fallback_rate: float
    round_trip_exact: bool


def load_frontier_mix_cache(
    data_dir: str | Path | None = None,
    pattern: str = "o200k",
) -> tuple[Counter[bytes], int, int, str]:
    """
    Load the pre-tokenized 58.4 MB multi-domain corpus cache if present, or
    assemble it from local ``data/*.txt`` files / built-in fallback.
    """
    base = Path(data_dir) if data_dir is not None else default_data_dir()
    cache_path = base / f"frontier_mix_{pattern}.pkl"
    if cache_path.exists():
        with cache_path.open("rb") as f:
            payload = pickle.load(f)
        return (
            payload["counts"],
            int(payload["total_bytes"]),
            int(payload["total_chunks"]),
            "Frontier Multi-Domain Mix (WikiText-2 + TinyStories + CPython Code)",
        )

    txt_files = [
        base / "wikitext2_train.txt",
        base / "tinystories_valid.txt",
        base / "cpython_code_sample.txt",
    ]
    existing = [p for p in txt_files if p.exists()]
    _, compiled = compile_pattern(pattern)
    counts: Counter[bytes] = Counter()
    total_chunks = 0
    total_bytes = 0

    if existing:
        for p in existing:
            txt = p.read_text(encoding="utf-8", errors="replace")
            total_bytes += len(txt.encode("utf-8"))
            for m in compiled.finditer(txt):
                counts[m.group(0).encode("utf-8")] += 1
                total_chunks += 1
        base.mkdir(parents=True, exist_ok=True)
        with cache_path.open("wb") as f:
            pickle.dump(
                {"total_bytes": total_bytes, "total_chunks": total_chunks, "counts": counts},
                f,
            )
        label = f"Local Standard Mix ({len(existing)} datasets)"
        return counts, total_bytes, total_chunks, label

    docs = get_realistic_corpus(repeat=6)
    for doc in docs:
        total_bytes += len(doc.encode("utf-8"))
        for m in compiled.finditer(doc):
            counts[m.group(0).encode("utf-8")] += 1
            total_chunks += 1
    return counts, total_bytes, total_chunks, "Built-in Multi-Domain Fallback"


class LiveBPESession:
    """Stateful BPE trainer starting from 256 raw bytes with pause & live tokenize."""

    def __init__(
        self,
        chunk_counts: Counter[bytes],
        *,
        total_bytes: int,
        total_chunks: int,
        corpus_label: str,
        target_vocab_size: int = 32_768,
        pattern: str = "o200k",
        min_frequency: int = 2,
    ) -> None:
        self.chunk_counts = chunk_counts
        self.total_bytes = total_bytes
        self.total_chunks = total_chunks
        self.corpus_label = corpus_label
        self.target_vocab_size = max(BASE_VOCAB_SIZE + 1, target_vocab_size)
        self.pattern_str, self._compiled_pattern = compile_pattern(pattern)
        self.pattern_name = pattern
        self.min_frequency = min_frequency

        self.words: list[_WordState] = []
        self.pair_counts: dict[tuple[int, int], int] = {}
        self.pair_chunks: dict[tuple[int, int], set[int]] = {}
        self.heap: list[tuple[int, tuple[int, int]]] = []
        self.total_pair_occurrences: int = 0

        self.id_to_token: list[bytes] = []
        self.token_to_id: dict[bytes, int] = {}
        self.merges: list[tuple[tuple[int, int], int]] = []
        self.pair_ranks: dict[tuple[int, int], int] = {}
        self.history: list[LiveMergeEvent] = []
        self.init_seconds: float = 0.0
        self.finished: bool = False

        # Cached inference tokenizer synced lazily to len(self.merges).
        self._live_tok: FrontierTokenizer | None = None
        self._live_tok_merges_len: int = -1

        self.reset()

    @classmethod
    def from_texts(
        cls,
        texts: Iterable[str],
        *,
        corpus_label: str = "Custom Corpus",
        target_vocab_size: int = 32_768,
        pattern: str = "o200k",
        min_frequency: int = 2,
    ) -> LiveBPESession:
        """Create a ``LiveBPESession`` directly from raw text strings."""
        _, compiled = compile_pattern(pattern)
        counts: Counter[bytes] = Counter()
        total_chunks = 0
        total_bytes = 0
        for doc in texts:
            total_bytes += len(doc.encode("utf-8"))
            for m in compiled.finditer(doc):
                counts[m.group(0).encode("utf-8")] += 1
                total_chunks += 1
        return cls(
            counts,
            total_bytes=total_bytes,
            total_chunks=total_chunks,
            corpus_label=corpus_label,
            target_vocab_size=target_vocab_size,
            pattern=pattern,
            min_frequency=min_frequency,
        )

    @classmethod
    def from_frontier_corpus(
        cls,
        *,
        data_dir: str | Path | None = None,
        target_vocab_size: int = 32_768,
        pattern: str = "o200k",
        min_frequency: int = 2,
    ) -> LiveBPESession:
        """Create a session from the cached 58.4 MB frontier multi-domain mix."""
        counts, total_bytes, total_chunks, label = load_frontier_mix_cache(
            data_dir=data_dir, pattern=pattern
        )
        return cls(
            counts,
            total_bytes=total_bytes,
            total_chunks=total_chunks,
            corpus_label=label,
            target_vocab_size=target_vocab_size,
            pattern=pattern,
            min_frequency=min_frequency,
        )

    def reset(self) -> None:
        """Reset vocabulary back to scratch (IDs 0..255 only, 0 merges)."""
        t0 = time.perf_counter()
        self.id_to_token = [bytes([b]) for b in range(BASE_VOCAB_SIZE)]
        self.token_to_id = {bytes([b]): b for b in range(BASE_VOCAB_SIZE)}
        self.merges = []
        self.pair_ranks = {}
        self.history = []
        self.finished = False
        self._live_tok = None
        self._live_tok_merges_len = -1

        words: list[_WordState] = []
        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_chunks: dict[tuple[int, int], set[int]] = defaultdict(set)
        total_occ = 0

        for chunk, freq in self.chunk_counts.items():
            if len(chunk) < 2:
                continue
            word_id = len(words)
            ws = _WordState(chunk, freq)
            words.append(ws)
            toks = ws.tokens
            for i in range(len(toks) - 1):
                pair = (toks[i], toks[i + 1])
                pair_counts[pair] += freq
                pair_chunks[pair].add(word_id)
                total_occ += freq

        heap = [(-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= self.min_frequency]
        heapq.heapify(heap)

        self.words = words
        self.pair_counts = pair_counts
        self.pair_chunks = pair_chunks
        self.heap = heap
        self.total_pair_occurrences = total_occ
        self.init_seconds = time.perf_counter() - t0

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    @property
    def num_merges(self) -> int:
        return len(self.merges)

    def peek_next_winner(self) -> tuple[tuple[int, int], int] | None:
        """Peek at the highest-frequency live pair without merging it yet."""
        while self.heap:
            neg_cnt, candidate = self.heap[0]
            live_cnt = self.pair_counts.get(candidate, 0)
            if live_cnt == -neg_cnt and live_cnt >= self.min_frequency:
                return candidate, live_cnt
            heapq.heappop(self.heap)
        return None

    def step_one(self) -> LiveMergeEvent | None:
        """Execute a single BPE merge (pop top pair -> mint token -> update counts)."""
        if self.finished or len(self.id_to_token) >= self.target_vocab_size:
            self.finished = True
            return None

        popped = _pop_best_pair(self.heap, self.pair_counts, self.min_frequency)
        if popped is None:
            self.finished = True
            return None

        best_pair, best_freq = popped
        a, b = best_pair
        new_id = len(self.id_to_token)
        new_bytes = self.id_to_token[a] + self.id_to_token[b]
        self.id_to_token.append(new_bytes)
        self.token_to_id[new_bytes] = new_id
        self.merges.append((best_pair, new_id))
        self.pair_ranks[best_pair] = new_id

        touched, _, _ = _apply_pair_merge(
            self.words,
            self.pair_counts,
            self.pair_chunks,
            self.heap,
            best_pair,
            new_id,
            self.min_frequency,
            capture_sample=False,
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
            frequency=best_freq,
            touched_words=touched,
        )
        self.history.append(ev)
        if len(self.id_to_token) >= self.target_vocab_size:
            self.finished = True
        return ev

    def step_many(self, count: int) -> list[LiveMergeEvent]:
        """Run up to ``count`` merges in a tight loop and return produced events."""
        events: list[LiveMergeEvent] = []
        for _ in range(count):
            ev = self.step_one()
            if ev is None:
                break
            events.append(ev)
        return events

    def top_pair_stats(self, limit: int = 25) -> list[PairStat]:
        """Return the top ``limit`` highest-frequency adjacent pairs right now."""
        if not self.pair_counts:
            return []
        winner_info = self.peek_next_winner()
        winner_pair = winner_info[0] if winner_info is not None else None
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
                    is_next_winner=((a, b) == winner_pair),
                )
            )
        return stats

    def search_vocab(self, query: str = "", limit: int = 60) -> list[LiveMergeEvent]:
        """Return newest learned merges matching ``query`` (or latest ``limit``)."""
        q = query.strip().lower()
        if not q:
            return list(reversed(self.history[-limit:]))
        matches: list[LiveMergeEvent] = []
        for ev in reversed(self.history):
            if q in ev.merged_repr.lower() or q == str(ev.new_id):
                matches.append(ev)
                if len(matches) >= limit:
                    break
        return matches

    def _get_live_tokenizer(self) -> FrontierTokenizer:
        if self._live_tok is None or self._live_tok_merges_len != len(self.merges):
            self._live_tok = FrontierTokenizer(self.merges, pattern=self.pattern_name)
            self._live_tok_merges_len = len(self.merges)
        return self._live_tok

    def tokenize_live(self, text: str) -> LiveTokenization:
        """Tokenize ``text`` using the exact vocabulary learned so far."""
        tok = self._get_live_tokenizer()
        ids = tok.encode_ordinary(text)
        decoded = tok.decode(ids)
        num_bytes = len(text.encode("utf-8"))
        num_tokens = len(ids)
        raw_bytes_cnt = sum(1 for tid in ids if tid < BASE_VOCAB_SIZE)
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
            byte_fallback_rate=(raw_bytes_cnt / num_tokens) if num_tokens else 0.0,
            round_trip_exact=(decoded == text),
        )
