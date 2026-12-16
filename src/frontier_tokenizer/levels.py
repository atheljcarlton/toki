"""
Progressive "Code Your Own Frontier Tokenizer" levels and verification harness.

Seven hands-on coding levels that guide a learner from raw UTF-8 bytes to a
complete Byte-Level BPE trainer, min-heap/rank encoder, and lossless decoder.
"""

from __future__ import annotations

import traceback
from dataclasses import dataclass
from typing import Any, Callable

import regex

from frontier_tokenizer.patterns import CL100K_PATTERN, GPT2_PATTERN, O200K_PATTERN
from frontier_tokenizer.trainer import train_bpe


@dataclass(frozen=True)
class LevelCaseResult:
    """Result of running a single verification check on user code."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class LevelRunResult:
    """Aggregate result of executing and testing a user's level submission."""

    passed: bool
    cases: list[LevelCaseResult]
    live_preview: dict[str, Any]
    error: str | None = None


@dataclass(frozen=True)
class QuestLevel:
    """Definition of one playable level in Code Quest."""

    number: int
    key: str
    title: str
    fn_name: str
    idea: str
    hints: tuple[str, str]
    starter_code: str
    solution_code: str
    default_live_input: str
    verifier: Callable[[Callable[..., Any], str], tuple[list[LevelCaseResult], dict[str, Any]]]


def _verify_level_1(fn: Callable[..., Any], live_text: str) -> tuple[list[LevelCaseResult], dict[str, Any]]:
    checks = [
        ("ASCII 'Hi'", "Hi", [72, 105]),
        ("Accented 'café'", "café", [99, 97, 102, 195, 169]),
        ("4-byte emoji '🦀'", "🦀", [240, 159, 166, 128]),
        ("Empty string ''", "", []),
    ]
    results: list[LevelCaseResult] = []
    for name, inp, expected in checks:
        got = fn(inp)
        ok = got == expected
        results.append(
            LevelCaseResult(
                name=name,
                passed=ok,
                detail=f"got {got!r}" if ok else f"expected {expected!r}, got {got!r}",
            )
        )
    live_ids = fn(live_text)
    char_breakdown = [
        {"char": ch, "bytes": list(ch.encode("utf-8")), "hex": ch.encode("utf-8").hex(" ").upper()}
        for ch in live_text[:20]
    ]
    return results, {
        "kind": "bytes",
        "input": live_text,
        "output": live_ids,
        "chars": char_breakdown,
    }


def _verify_level_2(fn: Callable[..., Any], live_text: str) -> tuple[list[LevelCaseResult], dict[str, Any]]:
    checks = [
        ("CamelCase + digits", "camelCase 1234567", ["camel", "Case", " ", "123", "456", "7"]),
        ("Contraction + emoji", "I've 🦀!", ["I've", " 🦀!"]),
        ("Punctuation wall", "dog. dog!", ["dog", ".", " dog", "!"]),
    ]
    results: list[LevelCaseResult] = []
    for name, inp, expected in checks:
        got = fn(inp, O200K_PATTERN)
        ok = got == expected
        results.append(
            LevelCaseResult(
                name=name,
                passed=ok,
                detail=f"{got!r}" if ok else f"expected {expected!r}, got {got!r}",
            )
        )
    live_chunks = fn(live_text, O200K_PATTERN)
    return results, {
        "kind": "chunks",
        "input": live_text,
        "chunks": live_chunks,
        "gpt2": regex.findall(GPT2_PATTERN, live_text),
        "cl100k": regex.findall(CL100K_PATTERN, live_text),
    }


def _verify_level_3(fn: Callable[..., Any], live_text: str) -> tuple[list[LevelCaseResult], dict[str, Any]]:
    sample_chunks = [list(b" low")] * 5 + [list(b" lower")] * 2 + [list(b" newest")] * 6
    got1 = fn(sample_chunks)
    we_pair = (ord("w"), ord("e"))
    ok1 = isinstance(got1, dict) and got1.get(we_pair) == 8 and got1.get((ord("l"), ord("o"))) == 7

    got2 = fn([[97, 97, 97]])
    ok2 = got2 == {(97, 97): 2}

    got3 = fn([[65], []])
    ok3 = got3 == {}

    results = [
        LevelCaseResult(
            name="Tiny corpus ('w','e')==8, ('l','o')==7",
            passed=ok1,
            detail=f"('w','e')={got1.get(we_pair) if isinstance(got1, dict) else got1!r}",
        ),
        LevelCaseResult(
            name="Overlapping [97, 97, 97] -> {(97,97): 2}",
            passed=ok2,
            detail=f"got {got2!r}",
        ),
        LevelCaseResult(
            name="Single/empty chunks -> {}",
            passed=ok3,
            detail=f"got {got3!r}",
        ),
    ]
    live_chunks = [list(m.encode("utf-8")) for m in regex.findall(O200K_PATTERN, live_text)]
    live_counts = fn(live_chunks)
    top_pairs = sorted(live_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
    return results, {
        "kind": "pairs",
        "input": live_text,
        "top_pairs": [
            {"pair": p, "repr": f"{chr(p[0])!r}+{chr(p[1])!r}" if p[0] < 128 and p[1] < 128 else str(p), "count": c}
            for p, c in top_pairs
        ],
    }


def _verify_level_4(fn: Callable[..., Any], live_text: str) -> tuple[list[LevelCaseResult], dict[str, Any]]:
    checks = [
        (
            "Merge ('e','r')->256 in 'lower'",
            ([108, 111, 119, 101, 114], (101, 114), 256),
            [108, 111, 119, 256],
        ),
        (
            "Overlapping [97, 97, 97] (97,97)->256",
            ([97, 97, 97], (97, 97), 256),
            [256, 97],
        ),
        (
            "Four in a row [97, 97, 97, 97] -> [256, 256]",
            ([97, 97, 97, 97], (97, 97), 256),
            [256, 256],
        ),
    ]
    results: list[LevelCaseResult] = []
    for name, args, expected in checks:
        got = fn(*args)
        ok = got == expected
        results.append(
            LevelCaseResult(
                name=name,
                passed=ok,
                detail=f"got {got!r}" if ok else f"expected {expected!r}, got {got!r}",
            )
        )
    before = list(live_text.encode("utf-8"))
    pair = (before[0], before[1]) if len(before) >= 2 else (97, 98)
    after = fn(before, pair, 256)
    return results, {
        "kind": "merge",
        "input": live_text,
        "pair": pair,
        "before": before,
        "after": after,
    }


def _verify_level_5(fn: Callable[..., Any], live_text: str) -> tuple[list[LevelCaseResult], dict[str, Any]]:
    tiny = ["low " * 5, "lower " * 2, "newest " * 6]
    got_merges = fn(tiny, 260)
    ref_res = train_bpe(tiny, vocab_size=260, pattern="o200k", min_frequency=1)

    ok_len = isinstance(got_merges, list) and len(got_merges) == 4
    first_ok = bool(got_merges) and got_merges[0] == ref_res.merges[0]
    exact_ok = got_merges == ref_res.merges

    results = [
        LevelCaseResult(
            name="Learned 4 merges (vocab 256 -> 260)",
            passed=ok_len,
            detail=f"len={len(got_merges) if isinstance(got_merges, list) else type(got_merges).__name__}",
        ),
        LevelCaseResult(
            name="First merge wins highest freq pair -> ID 256",
            passed=first_ok,
            detail=f"got {got_merges[0] if got_merges else None!r}",
        ),
        LevelCaseResult(
            name="Exact merge sequence matches reference train_bpe()",
            passed=exact_ok,
            detail="exact match!" if exact_ok else f"expected {ref_res.merges!r}, got {got_merges!r}",
        ),
    ]

    live_merges = fn([live_text], 264)
    id_to_b = {b: bytes([b]) for b in range(256)}
    rendered: list[dict[str, Any]] = []
    for (a, b), nid in live_merges:
        id_to_b[nid] = id_to_b[a] + id_to_b[b]
        rendered.append(
            {
                "new_id": nid,
                "left": repr(id_to_b[a].decode("utf-8", errors="replace")),
                "right": repr(id_to_b[b].decode("utf-8", errors="replace")),
                "merged": repr(id_to_b[nid].decode("utf-8", errors="replace")),
            }
        )
    return results, {
        "kind": "train_merges",
        "input": live_text,
        "merges": rendered,
    }


def _verify_level_6(fn: Callable[..., Any], live_text: str) -> tuple[list[LevelCaseResult], dict[str, Any]]:
    tiny = ["low " * 5, "lower " * 2, "newest " * 6]
    res = train_bpe(tiny, vocab_size=262, pattern="o200k", min_frequency=1)
    pair_ranks = {pair: new_id for pair, new_id in res.merges}

    # Also test a rank-ordering trap: in "abc", (b,c)=256 must win before (a,b)=257!
    trap_ranks = {(ord("b"), ord("c")): 256, (ord("a"), ord("b")): 257, (ord("a"), 256): 258}
    got_trap = fn(b"abc", trap_ranks)
    ok_trap = got_trap == [258]

    got_newest = fn(b" newest", pair_ranks)
    from frontier_tokenizer import FrontierTokenizer

    ref_tok = FrontierTokenizer(res.merges, pattern="o200k")
    exp_newest = list(ref_tok._bpe_encode_chunk(b" newest"))
    ok_newest = got_newest == exp_newest

    got_unseen = fn(b"zqx", pair_ranks)
    ok_unseen = got_unseen == [ord("z"), ord("q"), ord("x")]

    results = [
        LevelCaseResult(
            name="Lowest rank wins over left-most pair ('abc' -> [258])",
            passed=ok_trap,
            detail=f"got {got_trap!r}",
        ),
        LevelCaseResult(
            name="Encodes ' newest' identically to FrontierTokenizer",
            passed=ok_newest,
            detail=f"got {got_newest!r}",
        ),
        LevelCaseResult(
            name="Unseen bytes 'zqx' fall back cleanly to raw bytes",
            passed=ok_unseen,
            detail=f"got {got_unseen!r}",
        ),
    ]

    # Encode each chunk of live_text with user's function using a richer vocab.
    rich_res = train_bpe(
        ["implementation camelCaseVar newest lower modern frontier tokenizer 12345 " * 3],
        vocab_size=290,
        pattern="o200k",
        min_frequency=2,
    )
    rich_ranks = {p: nid for p, nid in rich_res.merges}
    id_to_b = {b: bytes([b]) for b in range(256)}
    for (a, b), nid in rich_res.merges:
        id_to_b[nid] = id_to_b[a] + id_to_b[b]

    encoded_pieces: list[dict[str, Any]] = []
    for chunk_str in regex.findall(O200K_PATTERN, live_text):
        for tid in fn(chunk_str.encode("utf-8"), rich_ranks):
            raw = id_to_b[tid]
            encoded_pieces.append(
                {"id": tid, "repr": repr(raw.decode("utf-8", errors="replace")), "is_base": tid < 256}
            )
    return results, {
        "kind": "encode",
        "input": live_text,
        "tokens": encoded_pieces,
    }


def _verify_level_7(fn: Callable[..., Any], live_text: str) -> tuple[list[LevelCaseResult], dict[str, Any]]:
    id_to_bytes: dict[int, bytes] = {b: bytes([b]) for b in range(256)}
    id_to_bytes[256] = b"\xf0\x9f"  # First 2 bytes of '🦀'
    id_to_bytes[257] = b"\xa6\x80"  # Last 2 bytes of '🦀'
    id_to_bytes[258] = b"Hi "

    got_split_emoji = fn([258, 256, 257, 33], id_to_bytes)
    ok_emoji = got_split_emoji == "Hi 🦀!"

    got_empty = fn([], id_to_bytes)
    ok_empty = got_empty == ""

    # Invalid isolated UTF-8 byte should not crash (errors='replace').
    got_bad = fn([0xFF], id_to_bytes)
    ok_bad = isinstance(got_bad, str) and "\ufffd" in got_bad

    results = [
        LevelCaseResult(
            name="Reassembles split 4-byte emoji [F0 9F] + [A6 80] -> '🦀'",
            passed=ok_emoji,
            detail=f"got {got_split_emoji!r}",
        ),
        LevelCaseResult(
            name="Empty ID list -> ''",
            passed=ok_empty,
            detail=f"got {got_empty!r}",
        ),
        LevelCaseResult(
            name="Invalid byte [0xFF] uses replacement char safely",
            passed=ok_bad,
            detail=f"got {got_bad!r}",
        ),
    ]

    live_ids = list(live_text.encode("utf-8"))
    decoded = fn(live_ids, id_to_bytes)
    return results, {
        "kind": "decode",
        "input": live_text,
        "ids": live_ids,
        "decoded": decoded,
        "round_trip_exact": decoded == live_text,
    }


QUEST_LEVELS: tuple[QuestLevel, ...] = (
    QuestLevel(
        number=1,
        key="bytes",
        title="L1: UTF-8 Bytes (Zero <unk>)",
        fn_name="text_to_byte_ids",
        idea=(
            "Older tokenizers broke on typos or emojis and emitted <unk>. Modern frontier "
            "tokenizers encode text to UTF-8 bytes first so every character maps to base IDs 0..255."
        ),
        hints=(
            "Use Python's string `.encode('utf-8')` method to convert `str` into `bytes`.",
            "Calling `list(text.encode('utf-8'))` converts raw bytes directly into a list of ints 0..255.",
        ),
        starter_code=(
            "def text_to_byte_ids(text: str) -> list[int]:\n"
            '    """Convert any Unicode string into raw UTF-8 byte IDs (0..255)."""\n'
            "    # TODO: encode `text` as UTF-8 and return a list of integer byte values\n"
            "    return []\n"
        ),
        solution_code=(
            "def text_to_byte_ids(text: str) -> list[int]:\n"
            '    """Convert any Unicode string into raw UTF-8 byte IDs (0..255)."""\n'
            '    return list(text.encode("utf-8"))\n'
        ),
        default_live_input="Hi café 🦀!",
        verifier=_verify_level_1,
    ),
    QuestLevel(
        number=2,
        key="pretokenize",
        title="L2: Regex Pre-Tokenization",
        fn_name="pretokenize",
        idea=(
            "Before counting byte pairs, frontier tokenizers slice text with Unicode regexes "
            "(using the `regex` module, which supports \\p{L} and \\p{N}). Merges never cross these walls!"
        ),
        hints=(
            "The `regex` module is already imported in scope (do not use stdlib `re`—it lacks \\p{L}).",
            "Call `regex.findall(pattern, text)` to return the list of non-overlapping chunk strings.",
        ),
        starter_code=(
            "def pretokenize(text: str, pattern: str) -> list[str]:\n"
            '    """Split `text` into isolated chunks using Unicode-aware `regex`."""\n'
            "    # TODO: use `regex.findall(pattern, text)`\n"
            "    return []\n"
        ),
        solution_code=(
            "def pretokenize(text: str, pattern: str) -> list[str]:\n"
            '    """Split `text` into isolated chunks using Unicode-aware `regex`."""\n'
            "    return regex.findall(pattern, text)\n"
        ),
        default_live_input="camelCaseVar 1234567 I've 🦀!",
        verifier=_verify_level_2,
    ),
    QuestLevel(
        number=3,
        key="count_pairs",
        title="L3: Count Adjacent Pairs",
        fn_name="count_adjacent_pairs",
        idea=(
            "BPE learns by finding the most frequent adjacent pair `(seq[i], seq[i+1])` inside "
            "each pre-tokenized chunk. Overlapping pairs like `[97, 97, 97]` count twice!"
        ),
        hints=(
            "Loop over every `seq` in `chunks`, then loop `i` from `0` to `len(seq) - 2`.",
            "Increment `counts[(seq[i], seq[i + 1])] = counts.get(pair, 0) + 1`.",
        ),
        starter_code=(
            "def count_adjacent_pairs(chunks: list[list[int]]) -> dict[tuple[int, int], int]:\n"
            '    """Count every adjacent (left, right) pair within each chunk."""\n'
            "    counts: dict[tuple[int, int], int] = {}\n"
            "    # TODO: count adjacent pairs inside each `seq` in `chunks`\n"
            "    return counts\n"
        ),
        solution_code=(
            "def count_adjacent_pairs(chunks: list[list[int]]) -> dict[tuple[int, int], int]:\n"
            '    """Count every adjacent (left, right) pair within each chunk."""\n'
            "    counts: dict[tuple[int, int], int] = {}\n"
            "    for seq in chunks:\n"
            "        for i in range(len(seq) - 1):\n"
            "            pair = (seq[i], seq[i + 1])\n"
            "            counts[pair] = counts.get(pair, 0) + 1\n"
            "    return counts\n"
        ),
        default_live_input="newest lower low",
        verifier=_verify_level_3,
    ),
    QuestLevel(
        number=4,
        key="merge_pair",
        title="L4: Left-to-Right Pair Merge",
        fn_name="merge_pair",
        idea=(
            "Once a winning pair `(a, b)` is chosen, replace every adjacent `[a, b]` with `new_id` "
            "left-to-right. Be careful with runs like `[a, a, a]` -> `[new_id, a]` (advance `i += 2` on match!)."
        ),
        hints=(
            "Use a `while i < len(seq):` loop instead of `for` so you can skip 2 items on a match.",
            "If `i + 1 < len(seq) and seq[i] == pair[0] and seq[i + 1] == pair[1]`: append `new_id` and `i += 2`, else append `seq[i]` and `i += 1`.",
        ),
        starter_code=(
            "def merge_pair(seq: list[int], pair: tuple[int, int], new_id: int) -> list[int]:\n"
            '    """Replace every non-overlapping occurrence of `pair` with `new_id`."""\n'
            "    out: list[int] = []\n"
            "    i = 0\n"
            "    # TODO: scan left-to-right, jumping i += 2 when pair matches\n"
            "    return out\n"
        ),
        solution_code=(
            "def merge_pair(seq: list[int], pair: tuple[int, int], new_id: int) -> list[int]:\n"
            '    """Replace every non-overlapping occurrence of `pair` with `new_id`."""\n'
            "    out: list[int] = []\n"
            "    i = 0\n"
            "    n = len(seq)\n"
            "    while i < n:\n"
            "        if i + 1 < n and seq[i] == pair[0] and seq[i + 1] == pair[1]:\n"
            "            out.append(new_id)\n"
            "            i += 2\n"
            "        else:\n"
            "            out.append(seq[i])\n"
            "            i += 1\n"
            "    return out\n"
        ),
        default_live_input="aaaaab",
        verifier=_verify_level_4,
    ),
    QuestLevel(
        number=5,
        key="train_bpe",
        title="L5: Full BPE Training Loop",
        fn_name="train_bpe_vocab",
        idea=(
            "Combine Levels 1-4! Pre-tokenize with `O200K_PATTERN`, convert to byte lists, then loop "
            "`vocab_size - 256` times: count pairs, pick the highest frequency (breaking ties by smallest pair), "
            "mint `new_id = 256 + step`, and merge all chunks!"
        ),
        hints=(
            "Helpers `O200K_PATTERN`, `pretokenize`, `count_adjacent_pairs`, and `merge_pair` are available in scope.",
            "Break ties deterministically with `best_pair, _ = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))`.",
        ),
        starter_code=(
            "def train_bpe_vocab(corpus: list[str], vocab_size: int) -> list[tuple[tuple[int, int], int]]:\n"
            '    """Train BPE merges up to `vocab_size`, returning [((left, right), new_id), ...]."""\n'
            "    chunks: list[list[int]] = [\n"
            '        list(chunk.encode("utf-8"))\n'
            "        for doc in corpus\n"
            "        for chunk in regex.findall(O200K_PATTERN, doc)\n"
            "    ]\n"
            "    merges: list[tuple[tuple[int, int], int]] = []\n"
            "    # TODO: repeat (vocab_size - 256) times: count pairs, pick best, merge chunks\n"
            "    return merges\n"
        ),
        solution_code=(
            "def train_bpe_vocab(corpus: list[str], vocab_size: int) -> list[tuple[tuple[int, int], int]]:\n"
            '    """Train BPE merges up to `vocab_size`, returning [((left, right), new_id), ...]."""\n'
            "    chunks: list[list[int]] = [\n"
            '        list(chunk.encode("utf-8"))\n'
            "        for doc in corpus\n"
            "        for chunk in regex.findall(O200K_PATTERN, doc)\n"
            "    ]\n"
            "    merges: list[tuple[tuple[int, int], int]] = []\n"
            "    for step in range(vocab_size - 256):\n"
            "        counts: dict[tuple[int, int], int] = {}\n"
            "        for seq in chunks:\n"
            "            for i in range(len(seq) - 1):\n"
            "                p = (seq[i], seq[i + 1])\n"
            "                counts[p] = counts.get(p, 0) + 1\n"
            "        if not counts:\n"
            "            break\n"
            "        best_pair, _ = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))\n"
            "        new_id = 256 + step\n"
            "        merges.append((best_pair, new_id))\n"
            "        new_chunks: list[list[int]] = []\n"
            "        for seq in chunks:\n"
            "            merged: list[int] = []\n"
            "            i = 0\n"
            "            while i < len(seq):\n"
            "                if i + 1 < len(seq) and seq[i] == best_pair[0] and seq[i + 1] == best_pair[1]:\n"
            "                    merged.append(new_id)\n"
            "                    i += 2\n"
            "                else:\n"
            "                    merged.append(seq[i])\n"
            "                    i += 1\n"
            "            new_chunks.append(merged)\n"
            "        chunks = new_chunks\n"
            "    return merges\n"
        ),
        default_live_input="newest newest lower low low",
        verifier=_verify_level_5,
    ),
    QuestLevel(
        number=6,
        key="encode_chunk",
        title="L6: Rank-Ordered BPE Encode",
        fn_name="encode_chunk",
        idea=(
            "At inference time, we do NOT merge greedily left-to-right! Start with `ids = list(chunk)` "
            "and repeatedly find the adjacent pair `(ids[i], ids[i+1])` with the **lowest rank** in `pair_ranks`, "
            "then merge all occurrences of that pair (or that position) until no pairs remain in `pair_ranks`."
        ),
        hints=(
            "Inside `while len(ids) >= 2:`, inspect all adjacent pairs `(ids[i], ids[i+1])` present in `pair_ranks`.",
            "Pick `best_pair = min(candidates, key=lambda p: pair_ranks[p])` and merge it with `pair_ranks[best_pair]`.",
        ),
        starter_code=(
            "def encode_chunk(chunk: bytes, pair_ranks: dict[tuple[int, int], int]) -> list[int]:\n"
            '    """Encode one pre-tokenized byte chunk using lowest-rank-first BPE merging."""\n'
            "    ids = list(chunk)\n"
            "    # TODO: repeatedly find the adjacent pair with minimum rank in `pair_ranks` and merge it\n"
            "    return ids\n"
        ),
        solution_code=(
            "def encode_chunk(chunk: bytes, pair_ranks: dict[tuple[int, int], int]) -> list[int]:\n"
            '    """Encode one pre-tokenized byte chunk using lowest-rank-first BPE merging."""\n'
            "    ids = list(chunk)\n"
            "    while len(ids) >= 2:\n"
            "        candidates = [\n"
            "            (pair_ranks[(ids[i], ids[i + 1])], (ids[i], ids[i + 1]))\n"
            "            for i in range(len(ids) - 1)\n"
            "            if (ids[i], ids[i + 1]) in pair_ranks\n"
            "        ]\n"
            "        if not candidates:\n"
            "            break\n"
            "        rank, best_pair = min(candidates, key=lambda item: item[0])\n"
            "        merged: list[int] = []\n"
            "        i = 0\n"
            "        while i < len(ids):\n"
            "            if i + 1 < len(ids) and ids[i] == best_pair[0] and ids[i + 1] == best_pair[1]:\n"
            "                merged.append(rank)\n"
            "                i += 2\n"
            "            else:\n"
            "                merged.append(ids[i])\n"
            "                i += 1\n"
            "        ids = merged\n"
            "    return ids\n"
        ),
        default_live_input="implementation camelCase 12345",
        verifier=_verify_level_6,
    ),
    QuestLevel(
        number=7,
        key="decode",
        title="L7: Lossless Byte Reassembly",
        fn_name="decode_tokens",
        idea=(
            "A single BPE token can end in the middle of a multi-byte UTF-8 character (e.g. half an emoji). "
            "Therefore, NEVER decode tokens individually—join all token bytes into one `bytes` buffer first, "
            "then call `.decode('utf-8', errors='replace')` once!"
        ),
        hints=(
            "Build `raw = b''.join(id_to_bytes[tid] for tid in ids)`.",
            "Return `raw.decode('utf-8', errors='replace')`.",
        ),
        starter_code=(
            "def decode_tokens(ids: list[int], id_to_bytes: dict[int, bytes]) -> str:\n"
            '    """Concatenate raw token bytes first, then decode UTF-8 safely."""\n'
            "    # TODO: join `id_to_bytes[tid]` for every `tid` in `ids`, then decode UTF-8\n"
            '    return ""\n'
        ),
        solution_code=(
            "def decode_tokens(ids: list[int], id_to_bytes: dict[int, bytes]) -> str:\n"
            '    """Concatenate raw token bytes first, then decode UTF-8 safely."""\n'
            '    raw = b"".join(id_to_bytes[tid] for tid in ids)\n'
            '    return raw.decode("utf-8", errors="replace")\n'
        ),
        default_live_input="Hi 🦀! Round-trip exact!",
        verifier=_verify_level_7,
    ),
)


def run_level_code(
    level: QuestLevel,
    user_code: str,
    live_input: str | None = None,
) -> LevelRunResult:
    """
    Compile and execute ``user_code`` for ``level``, run its verification suite,
    and generate live preview data from ``live_input``.
    """
    scope: dict[str, Any] = {
        "regex": regex,
        "O200K_PATTERN": O200K_PATTERN,
        "CL100K_PATTERN": CL100K_PATTERN,
        "GPT2_PATTERN": GPT2_PATTERN,
    }
    try:
        exec(compile(user_code, f"<level_{level.number}>", "exec"), scope, scope)
    except Exception:
        return LevelRunResult(
            passed=False,
            cases=[],
            live_preview={},
            error=traceback.format_exc(limit=4),
        )

    fn = scope.get(level.fn_name)
    if not callable(fn):
        return LevelRunResult(
            passed=False,
            cases=[],
            live_preview={},
            error=f"Expected a function named `{level.fn_name}(...)`.",
        )

    text_probe = live_input if live_input is not None else level.default_live_input
    try:
        cases, live_preview = level.verifier(fn, text_probe)
    except Exception:
        return LevelRunResult(
            passed=False,
            cases=[],
            live_preview={},
            error=traceback.format_exc(limit=4),
        )

    all_passed = bool(cases) and all(c.passed for c in cases)
    return LevelRunResult(
        passed=all_passed,
        cases=cases,
        live_preview=live_preview,
        error=None,
    )
