"""
Fast, exact Byte-Level BPE training using an indexed doubly-linked word table
and a lazy max-heap.

How frontier tokenizers avoid the O(corpus * vocab) bottleneck
------------------------------------------------------------
Naive BPE rescans the entire corpus on every single merge step. On even a
10 MB corpus with 32,000 merges, that performs ~3.2e11 operations.

A modern trainer makes three structural optimizations that preserve *exact*
mathematical equivalence to naive BPE:

1. **Pre-token deduplication**: Count unique pre-tokenized byte chunks first.
   In natural text, millions of occurrences collapse into ~100k unique words.
2. **Doubly-linked symbol arrays**: Store each unique word as parallel
   ``tokens``, ``prev_idx``, ``next_idx`` integer arrays so merging adjacent
   tokens is O(1) without list reallocations.
3. **Inverted index + lazy max-heap**: Track ``pair_chunks[pair]`` (which
   unique words contain ``pair``) and a max-heap of ``(-count, pair)``.
   On each merge step, only the words actually containing the winning pair
   are touched, updating neighboring pair counts incrementally.
"""

from __future__ import annotations

import heapq
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator

import regex

from frontier_tokenizer.patterns import compile_pattern

BASE_VOCAB_SIZE = 256


@dataclass(frozen=True)
class TrainingResult:
    """Artifacts and summary metrics produced by BPE training."""

    # Maps exact byte sequence -> token rank/ID (0..vocab_size-1).
    # Base bytes 0..255 have IDs 0..255; merged tokens have IDs >= 256.
    token_to_id: dict[bytes, int]
    # Ordered list of merges as ((left_id, right_id), new_id) for inspection/export.
    merges: list[tuple[tuple[int, int], int]]
    pattern: str
    vocab_size: int
    unique_chunks: int
    total_chunks: int
    total_bytes: int
    elapsed_seconds: float


@dataclass(frozen=True)
class MergeTraceEvent:
    """Snapshot emitted on each merge step when ``on_merge`` is supplied."""

    step: int
    pair: tuple[int, int]
    new_id: int
    frequency: int
    left_bytes: bytes
    right_bytes: bytes
    merged_bytes: bytes
    affected_words: int
    sample_before: list[int] | None
    sample_after: list[int] | None
    top_candidates: list[tuple[tuple[int, int], int]]


def _snapshot_word(ws: _WordState) -> list[int]:
    out: list[int] = []
    cur = 0
    while cur != -1:
        out.append(ws.tokens[cur])
        cur = ws.next_idx[cur]
    return out


class _WordState:
    """Doubly-linked token sequence for a single unique pre-tokenized chunk."""

    __slots__ = ("tokens", "prev_idx", "next_idx", "freq")

    def __init__(self, chunk: bytes, freq: int) -> None:
        n = len(chunk)
        self.tokens: list[int] = list(chunk)
        self.prev_idx: list[int] = [i - 1 for i in range(n)]
        self.next_idx: list[int] = [i + 1 if i + 1 < n else -1 for i in range(n)]
        self.freq: int = freq


def _iter_pretokenized_chunks(
    texts: Iterable[str],
    compiled_pattern: regex.Pattern[str],
) -> Iterator[bytes]:
    for text in texts:
        for match in compiled_pattern.finditer(text):
            yield match.group(0).encode("utf-8")


def _pop_best_pair(
    heap: list[tuple[int, tuple[int, int]]],
    pair_counts: dict[tuple[int, int], int],
    min_frequency: int,
) -> tuple[tuple[int, int], int] | None:
    """Pop the highest-frequency live pair from ``heap``, skipping stale entries."""
    while heap:
        neg_cnt, candidate = heapq.heappop(heap)
        live_cnt = pair_counts.get(candidate, 0)
        if live_cnt == -neg_cnt and live_cnt >= min_frequency:
            return candidate, live_cnt
    return None


def _apply_pair_merge(
    words: list[_WordState],
    pair_counts: dict[tuple[int, int], int],
    pair_chunks: dict[tuple[int, int], set[int]],
    heap: list[tuple[int, tuple[int, int]]],
    best_pair: tuple[int, int],
    new_id: int,
    min_frequency: int,
    *,
    capture_sample: bool = False,
) -> tuple[int, list[int] | None, list[int] | None]:
    """Collapse ``best_pair`` -> ``new_id`` across touched words and update the heap."""
    a, b = best_pair
    affected_word_ids = pair_chunks.pop(best_pair, set())
    pair_counts.pop(best_pair, None)
    changed_pairs: set[tuple[int, int]] = set()

    sample_word_id = min(affected_word_ids) if (capture_sample and affected_word_ids) else -1
    sample_before: list[int] | None = None
    sample_after: list[int] | None = None

    for word_id in affected_word_ids:
        ws = words[word_id]
        if word_id == sample_word_id:
            sample_before = _snapshot_word(ws)
        toks = ws.tokens
        prev_idx = ws.prev_idx
        next_idx = ws.next_idx
        freq = ws.freq

        i = 0
        while i != -1:
            j = next_idx[i]
            if j == -1:
                break
            if toks[i] == a and toks[j] == b:
                left = prev_idx[i]
                right = next_idx[j]

                # Remove counts for adjacent pairs broken by merging (i, j).
                if left != -1:
                    old_left = (toks[left], a)
                    if old_left != best_pair:
                        pair_counts[old_left] -= freq
                        changed_pairs.add(old_left)

                if right != -1:
                    old_right = (b, toks[right])
                    if old_right != best_pair:
                        pair_counts[old_right] -= freq
                        changed_pairs.add(old_right)

                # Collapse j into i in-place.
                toks[i] = new_id
                next_idx[i] = right
                if right != -1:
                    prev_idx[right] = i

                # Add counts for newly created adjacent pairs.
                if left != -1:
                    new_left = (toks[left], new_id)
                    pair_counts[new_left] += freq
                    pair_chunks[new_left].add(word_id)
                    changed_pairs.add(new_left)

                if right != -1:
                    new_right = (new_id, toks[right])
                    pair_counts[new_right] += freq
                    pair_chunks[new_right].add(word_id)
                    changed_pairs.add(new_right)

                i = right
            else:
                i = j

        if word_id == sample_word_id:
            sample_after = _snapshot_word(ws)

    # Push updated counts for touched pairs; stale entries are skipped lazily.
    for pair in changed_pairs:
        cnt = pair_counts.get(pair, 0)
        if cnt >= min_frequency:
            heapq.heappush(heap, (-cnt, pair))
        elif cnt <= 0:
            pair_counts.pop(pair, None)
            pair_chunks.pop(pair, None)

    return len(affected_word_ids), sample_before, sample_after


def train_bpe(
    texts: Iterable[str],
    vocab_size: int = 1024,
    pattern: str = "o200k",
    min_frequency: int = 2,
    on_merge: Callable[[MergeTraceEvent], None] | None = None,
) -> TrainingResult:
    """
    Train a Byte-Level BPE vocabulary using an indexed max-heap algorithm.

    Parameters
    ----------
    texts:
        Iterable of training strings (streamed; never concatenated into one string).
    vocab_size:
        Target vocabulary size excluding special tokens (must be >= 256).
        Modern frontier LLMs use 100,256 (GPT-4), 128,000 (Llama 3), or 200,000 (GPT-4o),
        often padded to a multiple of 64 or 128 for GPU Tensor Core alignment.
    pattern:
        Named frontier pattern (``'o200k'``, ``'cl100k'``, ``'gpt2'``) or raw regex.
    min_frequency:
        Stop merging once the most frequent pair occurs fewer than this many times.
    """
    if vocab_size < BASE_VOCAB_SIZE:
        raise ValueError(f"vocab_size must be >= {BASE_VOCAB_SIZE}, got {vocab_size}")
    if min_frequency < 1:
        raise ValueError(f"min_frequency must be >= 1, got {min_frequency}")

    t0 = time.perf_counter()
    pattern_str, compiled_pattern = compile_pattern(pattern)

    # Step 1: Pre-tokenize & deduplicate chunks into a word-frequency table.
    chunk_counts: Counter[bytes] = Counter()
    total_chunks = 0
    total_bytes = 0
    for chunk in _iter_pretokenized_chunks(texts, compiled_pattern):
        chunk_counts[chunk] += 1
        total_chunks += 1
        total_bytes += len(chunk)

    # Initialize base vocabulary: raw bytes 0..255 -> IDs 0..255.
    token_to_id: dict[bytes, int] = {bytes([b]): b for b in range(BASE_VOCAB_SIZE)}
    id_to_token: list[bytes] = [bytes([b]) for b in range(BASE_VOCAB_SIZE)]
    merges: list[tuple[tuple[int, int], int]] = []

    # Step 2: Build linked word states, initial pair counts, and inverted index.
    words: list[_WordState] = []
    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    pair_chunks: dict[tuple[int, int], set[int]] = defaultdict(set)

    for chunk, freq in chunk_counts.items():
        if len(chunk) < 2:
            # Single-byte chunks never form pairs and cannot be merged.
            continue
        word_id = len(words)
        ws = _WordState(chunk, freq)
        words.append(ws)
        toks = ws.tokens
        for i in range(len(toks) - 1):
            pair = (toks[i], toks[i + 1])
            pair_counts[pair] += freq
            pair_chunks[pair].add(word_id)

    # Max-heap via negated counts; ties break deterministically on smallest (a, b).
    heap: list[tuple[int, tuple[int, int]]] = [
        (-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= min_frequency
    ]
    heapq.heapify(heap)

    num_merges_target = vocab_size - BASE_VOCAB_SIZE

    # Step 3: Iteratively pop the highest-frequency valid pair and apply local updates.
    for merge_idx in range(num_merges_target):
        popped = _pop_best_pair(heap, pair_counts, min_frequency)
        if popped is None:
            break
        best_pair, best_freq = popped

        top_candidates: list[tuple[tuple[int, int], int]] = []
        if on_merge is not None:
            top_candidates = heapq.nlargest(
                4,
                pair_counts.items(),
                key=lambda kv: (kv[1], (-kv[0][0], -kv[0][1])),
            )

        a, b = best_pair
        new_id = len(id_to_token)
        new_bytes = id_to_token[a] + id_to_token[b]
        id_to_token.append(new_bytes)
        token_to_id[new_bytes] = new_id
        merges.append((best_pair, new_id))

        affected_count, sample_before, sample_after = _apply_pair_merge(
            words,
            pair_counts,
            pair_chunks,
            heap,
            best_pair,
            new_id,
            min_frequency,
            capture_sample=(on_merge is not None),
        )

        if on_merge is not None:
            on_merge(
                MergeTraceEvent(
                    step=merge_idx + 1,
                    pair=best_pair,
                    new_id=new_id,
                    frequency=best_freq,
                    left_bytes=id_to_token[a],
                    right_bytes=id_to_token[b],
                    merged_bytes=new_bytes,
                    affected_words=affected_count,
                    sample_before=sample_before,
                    sample_after=sample_after,
                    top_candidates=top_candidates,
                )
            )

    elapsed = time.perf_counter() - t0
    return TrainingResult(
        token_to_id=token_to_id,
        merges=merges,
        pattern=pattern_str,
        vocab_size=len(id_to_token),
        unique_chunks=len(chunk_counts),
        total_chunks=total_chunks,
        total_bytes=total_bytes,
        elapsed_seconds=elapsed,
    )


def train_bpe_naive(
    texts: Iterable[str],
    vocab_size: int = 1024,
    pattern: str = "o200k",
    min_frequency: int = 2,
) -> TrainingResult:
    """
    Simple reference BPE trainer (O(unique_chunks * merges)) for verification
    and teaching. Produces the exact same merges as ``train_bpe``.
    """
    if vocab_size < BASE_VOCAB_SIZE:
        raise ValueError(f"vocab_size must be >= {BASE_VOCAB_SIZE}, got {vocab_size}")
    if min_frequency < 1:
        raise ValueError(f"min_frequency must be >= 1, got {min_frequency}")

    t0 = time.perf_counter()
    pattern_str, compiled_pattern = compile_pattern(pattern)

    chunk_counts: Counter[bytes] = Counter()
    total_chunks = 0
    total_bytes = 0
    for chunk in _iter_pretokenized_chunks(texts, compiled_pattern):
        chunk_counts[chunk] += 1
        total_chunks += 1
        total_bytes += len(chunk)

    vocab_seqs: list[tuple[list[int], int]] = [
        (list(chunk), freq) for chunk, freq in chunk_counts.items() if len(chunk) >= 2
    ]

    token_to_id: dict[bytes, int] = {bytes([b]): b for b in range(BASE_VOCAB_SIZE)}
    id_to_token: list[bytes] = [bytes([b]) for b in range(BASE_VOCAB_SIZE)]
    merges: list[tuple[tuple[int, int], int]] = []

    for _ in range(vocab_size - BASE_VOCAB_SIZE):
        counts: dict[tuple[int, int], int] = defaultdict(int)
        for seq, freq in vocab_seqs:
            for i in range(len(seq) - 1):
                counts[(seq[i], seq[i + 1])] += freq

        if not counts:
            break

        best_pair, best_freq = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if best_freq < min_frequency:
            break

        a, b = best_pair
        new_id = len(id_to_token)
        new_bytes = id_to_token[a] + id_to_token[b]
        id_to_token.append(new_bytes)
        token_to_id[new_bytes] = new_id
        merges.append((best_pair, new_id))

        new_vocab_seqs: list[tuple[list[int], int]] = []
        for seq, freq in vocab_seqs:
            merged: list[int] = []
            i = 0
            n = len(seq)
            while i < n:
                if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(seq[i])
                    i += 1
            new_vocab_seqs.append((merged, freq))
        vocab_seqs = new_vocab_seqs

    elapsed = time.perf_counter() - t0
    return TrainingResult(
        token_to_id=token_to_id,
        merges=merges,
        pattern=pattern_str,
        vocab_size=len(id_to_token),
        unique_chunks=len(chunk_counts),
        total_chunks=total_chunks,
        total_bytes=total_bytes,
        elapsed_seconds=elapsed,
    )
