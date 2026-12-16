"""
Progressive 7-level "Code Your Own UTF-8 Encoder & Streaming Decoder" quest.

Teaches RFC 3629 bit-level UTF-8 encoding, self-synchronizing byte roles,
overlong/surrogate security validation, and stateful incremental streaming
decoding (the exact engine behind ``StreamingDecoder``).
"""

from __future__ import annotations

from typing import Any, Callable

from frontier_tokenizer.levels import LevelCaseResult, QuestLevel


def _expect_raises(fn: Callable[..., Any], *args: Any, exc_type: type[Exception] = ValueError) -> bool:
    try:
        fn(*args)
    except exc_type:
        return True
    except Exception:
        return False
    return False


def _verify_utf8_1(fn: Callable[..., Any], live_text: str) -> tuple[list[LevelCaseResult], dict[str, Any]]:
    checks = [
        ("ASCII 'A' (0x41) -> 1 byte", ord("A"), 1),
        ("Max 1-byte (0x7F) -> 1 byte", 0x7F, 1),
        ("Min 2-byte (0x80) -> 2 bytes", 0x80, 2),
        ("CJK '中' (0x4E2D) -> 3 bytes", ord("中"), 3),
        ("Emoji '🦀' (0x1F980) -> 4 bytes", ord("🦀"), 4),
    ]
    results: list[LevelCaseResult] = []
    for name, cp, expected in checks:
        got = fn(cp)
        ok = got == expected
        results.append(
            LevelCaseResult(
                name=name,
                passed=ok,
                detail=f"got {got!r}" if ok else f"expected {expected!r}, got {got!r}",
            )
        )
    surr_ok = _expect_raises(fn, 0xD800) and _expect_raises(fn, 0x110000)
    results.append(
        LevelCaseResult(
            name="Rejects surrogate (0xD800) & > 0x10FFFF",
            passed=surr_ok,
            detail="raised ValueError" if surr_ok else "did not raise ValueError",
        )
    )
    items = [
        {
            "char": ch,
            "cp": f"U+{ord(ch):04X}",
            "bits": bin(ord(ch))[2:],
            "byte_len": fn(ord(ch)),
        }
        for ch in live_text[:16]
    ]
    return results, {"kind": "utf8_len", "input": live_text, "items": items}


def _verify_utf8_2(fn: Callable[..., Any], live_text: str) -> tuple[list[LevelCaseResult], dict[str, Any]]:
    checks = [
        ("1-byte 'A' (U+0041) -> [0x41]", ord("A"), [0x41]),
        ("2-byte 'é' (U+00E9) -> [0xC3, 0xA9]", ord("é"), [0xC3, 0xA9]),
        ("3-byte '中' (U+4E2D) -> [0xE4, 0xB8, 0xAD]", ord("中"), [0xE4, 0xB8, 0xAD]),
        ("4-byte '🦀' (U+1F980) -> [0xF0, 0x9F, 0xA6, 0x80]", ord("🦀"), [0xF0, 0x9F, 0xA6, 0x80]),
    ]
    results: list[LevelCaseResult] = []
    for name, cp, expected in checks:
        got = fn(cp)
        ok = got == expected
        results.append(
            LevelCaseResult(
                name=name,
                passed=ok,
                detail=f"{[hex(b) for b in got]}" if ok else f"expected {expected!r}, got {got!r}",
            )
        )
    surr_ok = _expect_raises(fn, 0xD800)
    results.append(
        LevelCaseResult(
            name="Rejects UTF-16 surrogate 0xD800",
            passed=surr_ok,
            detail="raised ValueError" if surr_ok else "did not raise ValueError",
        )
    )
    packed = [
        {
            "char": ch,
            "cp": f"U+{ord(ch):04X}",
            "bytes": fn(ord(ch)),
            "bins": [f"{b:08b}" for b in fn(ord(ch))],
            "hex": " ".join(f"{b:02X}" for b in fn(ord(ch))),
        }
        for ch in live_text[:10]
    ]
    return results, {"kind": "utf8_pack", "input": live_text, "packed": packed}


def _verify_utf8_3(fn: Callable[..., Any], live_text: str) -> tuple[list[LevelCaseResult], dict[str, Any]]:
    probes = [
        ("ASCII + space", "Hello!"),
        ("Accented Latin", "café naïve"),
        ("Multilingual + Emoji", "日本語 🦀🧪"),
        ("Empty string", ""),
    ]
    results: list[LevelCaseResult] = []
    for name, txt in probes:
        got = fn(txt)
        expected = txt.encode("utf-8")
        ok = isinstance(got, (bytes, bytearray)) and bytes(got) == expected
        results.append(
            LevelCaseResult(
                name=name,
                passed=ok,
                detail=f"{bytes(got).hex(' ').upper()}" if ok else f"expected {expected!r}, got {got!r}",
            )
        )
    live_got = bytes(fn(live_text))
    live_exp = live_text.encode("utf-8")
    return results, {
        "kind": "utf8_str",
        "input": live_text,
        "got_hex": live_got.hex(" ").upper(),
        "expected_hex": live_exp.hex(" ").upper(),
        "exact": live_got == live_exp,
    }


def _verify_utf8_4(fn: Callable[..., Any], live_text: str) -> tuple[list[LevelCaseResult], dict[str, Any]]:
    checks = [
        ("0x41 ('A') -> ('ascii', 1)", 0x41, ("ascii", 1)),
        ("0x9F (continuation) -> ('cont', 0)", 0x9F, ("cont", 0)),
        ("0xC3 (2-byte lead) -> ('lead2', 2)", 0xC3, ("lead2", 2)),
        ("0xE4 (3-byte lead) -> ('lead3', 3)", 0xE4, ("lead3", 3)),
        ("0xF0 (4-byte lead) -> ('lead4', 4)", 0xF0, ("lead4", 4)),
        ("0xC0 / 0xFF -> ('invalid', -1)", 0xC0, ("invalid", -1)),
    ]
    results: list[LevelCaseResult] = []
    for name, b, expected in checks:
        got = fn(b)
        ok = got == expected
        results.append(
            LevelCaseResult(
                name=name,
                passed=ok,
                detail=f"got {got!r}" if ok else f"expected {expected!r}, got {got!r}",
            )
        )
    raw = live_text.encode("utf-8")
    classified = [
        {"byte": b, "hex": f"{b:02X}", "role": fn(b)[0], "len": fn(b)[1]}
        for b in raw[:20]
    ]
    return results, {"kind": "utf8_roles", "input": live_text, "roles": classified}


def _verify_utf8_5(fn: Callable[..., Any], live_text: str) -> tuple[list[LevelCaseResult], dict[str, Any]]:
    checks = [
        ("[0x41] -> 0x41 ('A')", [0x41], ord("A")),
        ("[0xC3, 0xA9] -> 0xE9 ('é')", [0xC3, 0xA9], ord("é")),
        ("[0xE4, 0xB8, 0xAD] -> 0x4E2D ('中')", [0xE4, 0xB8, 0xAD], ord("中")),
        ("[0xF0, 0x9F, 0xA6, 0x80] -> 0x1F980 ('🦀')", [0xF0, 0x9F, 0xA6, 0x80], ord("🦀")),
    ]
    results: list[LevelCaseResult] = []
    for name, seq, expected in checks:
        got = fn(seq)
        ok = got == expected
        results.append(
            LevelCaseResult(
                name=name,
                passed=ok,
                detail=f"U+{got:04X}" if ok else f"expected U+{expected:04X}, got {got!r}",
            )
        )
    overlong_ok = _expect_raises(fn, [0xC0, 0xAF]) and _expect_raises(fn, [0xE0, 0x80, 0xAF])
    surrogate_ok = _expect_raises(fn, [0xED, 0xA0, 0x80])
    results.append(
        LevelCaseResult(
            name="Blocks overlong '/' ([0xC0, 0xAF])",
            passed=overlong_ok,
            detail="blocked with ValueError" if overlong_ok else "security check failed",
        )
    )
    results.append(
        LevelCaseResult(
            name="Blocks UTF-16 surrogate ([0xED, 0xA0, 0x80])",
            passed=surrogate_ok,
            detail="blocked with ValueError" if surrogate_ok else "surrogate allowed",
        )
    )

    sample_seq = list(live_text[0].encode("utf-8")) if live_text else [0x41]
    cp = fn(sample_seq)
    return results, {
        "kind": "utf8_unpack",
        "input": live_text,
        "seq": [f"{b:02X}" for b in sample_seq],
        "cp": f"U+{cp:04X}",
        "char": chr(cp),
    }


def _verify_utf8_6(fn: Callable[..., Any], live_text: str) -> tuple[list[LevelCaseResult], dict[str, Any]]:
    checks = [
        ("Multilingual + emoji", "café 中 🦀!".encode("utf-8"), "café 中 🦀!"),
        ("Truncated emoji b'Hi \\xf0\\x9f'", b"Hi \xf0\x9f", "Hi \ufffd"),
        ("Stray continuation b'a\\x80b'", b"a\x80b", "a\ufffdb"),
    ]
    results: list[LevelCaseResult] = []
    for name, raw, expected in checks:
        got = fn(raw)
        ok = got == expected
        results.append(
            LevelCaseResult(
                name=name,
                passed=ok,
                detail=f"got {got!r}" if ok else f"expected {expected!r}, got {got!r}",
            )
        )
    raw_live = live_text.encode("utf-8")
    decoded = fn(raw_live)
    return results, {
        "kind": "utf8_decode_str",
        "input": live_text,
        "hex": raw_live.hex(" ").upper(),
        "decoded": decoded,
        "exact": decoded == live_text,
    }


def _verify_utf8_7(cls: Callable[..., Any], live_text: str) -> tuple[list[LevelCaseResult], dict[str, Any]]:
    dec = cls()
    steps_emoji = [dec.push(bytes([b])) for b in "🦀".encode("utf-8")]
    tail_emoji = dec.flush()
    ok_emoji = steps_emoji == ["", "", "", "🦀"] and tail_emoji == ""

    dec2 = cls()
    out_trunc = dec2.push(b"Hi \xf0\x9f")
    out_flush = dec2.flush()
    ok_trunc = out_trunc == "Hi " and out_flush == "\ufffd"

    dec3 = cls()
    out_recover = dec3.push(b"a\x80b") + dec3.flush()
    ok_recover = out_recover == "a\ufffdb"

    results = [
        LevelCaseResult(
            name="Streams '🦀' byte-by-byte -> ['', '', '', '🦀']",
            passed=ok_emoji,
            detail=f"got {steps_emoji!r}",
        ),
        LevelCaseResult(
            name="Buffers incomplete tail, flush() emits '\\ufffd'",
            passed=ok_trunc,
            detail=f"push={out_trunc!r}, flush={out_flush!r}",
        ),
        LevelCaseResult(
            name="Recovers after stray continuation byte b'a\\x80b'",
            passed=ok_recover,
            detail=f"got {out_recover!r}",
        ),
    ]

    dec_live = cls()
    raw_live = live_text.encode("utf-8")
    stream_log: list[dict[str, Any]] = []
    assembled: list[str] = []
    for b in raw_live[:24]:
        emitted = dec_live.push(bytes([b]))
        assembled.append(emitted)
        stream_log.append({"hex": f"{b:02X}", "emitted": emitted})
    assembled.append(dec_live.flush())
    return results, {
        "kind": "utf8_stream",
        "input": live_text,
        "stream_log": stream_log,
        "reassembled": "".join(assembled),
    }


UTF8_QUEST_LEVELS: tuple[QuestLevel, ...] = (
    QuestLevel(
        number=1,
        key="utf8_len",
        title="L1: UTF-8 Length Tiers",
        fn_name="codepoint_byte_len",
        idea=(
            "Unicode defines codepoints from 0 to 0x10FFFF. UTF-8 uses 1 to 4 bytes depending on "
            "how many bits are needed: <=0x7F (7 bits -> 1B), <=0x7FF (11 bits -> 2B), "
            "<=0xFFFF (16 bits -> 3B), <=0x10FFFF (21 bits -> 4B). Surrogates 0xD800..0xDFFF are illegal."
        ),
        hints=(
            "First validate: `if not (0 <= cp <= 0x10FFFF) or (0xD800 <= cp <= 0xDFFF): raise ValueError(...)`.",
            "Then return `1` if `cp <= 0x7F`, `2` if `cp <= 0x7FF`, `3` if `cp <= 0xFFFF`, else `4`.",
        ),
        starter_code=(
            "def codepoint_byte_len(cp: int) -> int:\n"
            '    """Return UTF-8 byte length (1..4) for `cp`, rejecting surrogates/out-of-range."""\n'
            "    # TODO: raise ValueError if cp is outside 0..0x10FFFF or in 0xD800..0xDFFF\n"
            "    # TODO: return 1, 2, 3, or 4 based on UTF-8 thresholds\n"
            "    return 1\n"
        ),
        solution_code=(
            "def codepoint_byte_len(cp: int) -> int:\n"
            '    """Return UTF-8 byte length (1..4) for `cp`, rejecting surrogates/out-of-range."""\n'
            "    if not (0 <= cp <= 0x10FFFF) or (0xD800 <= cp <= 0xDFFF):\n"
            '        raise ValueError(f"Invalid Unicode codepoint: {cp!r}")\n'
            "    if cp <= 0x7F:\n"
            "        return 1\n"
            "    if cp <= 0x7FF:\n"
            "        return 2\n"
            "    if cp <= 0xFFFF:\n"
            "        return 3\n"
            "    return 4\n"
        ),
        default_live_input="Aé中🦀",
        verifier=_verify_utf8_1,
    ),
    QuestLevel(
        number=2,
        key="utf8_pack",
        title="L2: Bit-Slicing & Prefix Headers",
        fn_name="encode_codepoint",
        idea=(
            "UTF-8 packs codepoint bits 6 bits at a time into `10xxxxxx` continuation bytes "
            "(`0x80 | (bits & 0x3F)`), while the leading byte signals total length with leading 1s: "
            "1B `0xxxxxxx`, 2B `110xxxxx`, 3B `1110xxxx`, 4B `11110xxx`."
        ),
        hints=(
            "For 2 bytes: `[0xC0 | (cp >> 6), 0x80 | (cp & 0x3F)]`. Notice `0xC0` is `11000000` and `0x80` is `10000000`!",
            "For 3 bytes: `[0xE0 | (cp >> 12), 0x80 | ((cp >> 6) & 0x3F), 0x80 | (cp & 0x3F)]`; "
            "for 4 bytes start with `0xF0 | (cp >> 18)`.",
        ),
        starter_code=(
            "def encode_codepoint(cp: int) -> list[int]:\n"
            '    """Encode one Unicode codepoint `cp` into 1..4 UTF-8 byte ints."""\n'
            "    if not (0 <= cp <= 0x10FFFF) or (0xD800 <= cp <= 0xDFFF):\n"
            '        raise ValueError(f"Invalid codepoint: {cp!r}")\n'
            "    # TODO: pack `cp` into 1, 2, 3, or 4 UTF-8 bytes using >> and &\n"
            "    return [cp]\n"
        ),
        solution_code=(
            "def encode_codepoint(cp: int) -> list[int]:\n"
            '    """Encode one Unicode codepoint `cp` into 1..4 UTF-8 byte ints."""\n'
            "    if not (0 <= cp <= 0x10FFFF) or (0xD800 <= cp <= 0xDFFF):\n"
            '        raise ValueError(f"Invalid codepoint: {cp!r}")\n'
            "    if cp <= 0x7F:\n"
            "        return [cp]\n"
            "    if cp <= 0x7FF:\n"
            "        return [0xC0 | (cp >> 6), 0x80 | (cp & 0x3F)]\n"
            "    if cp <= 0xFFFF:\n"
            "        return [0xE0 | (cp >> 12), 0x80 | ((cp >> 6) & 0x3F), 0x80 | (cp & 0x3F)]\n"
            "    return [\n"
            "        0xF0 | (cp >> 18),\n"
            "        0x80 | ((cp >> 12) & 0x3F),\n"
            "        0x80 | ((cp >> 6) & 0x3F),\n"
            "        0x80 | (cp & 0x3F),\n"
            "    ]\n"
        ),
        default_live_input="Aé中🦀",
        verifier=_verify_utf8_2,
    ),
    QuestLevel(
        number=3,
        key="utf8_encode_str",
        title="L3: Full UTF-8 String Encoder",
        fn_name="encode_utf8",
        idea=(
            "Now encode an entire string into `bytes` without calling `.encode('utf-8')`! "
            "Iterate over every character `ch` in `text`, convert `ord(ch)` into UTF-8 bytes, "
            "and append them to a `bytearray`."
        ),
        hints=(
            "Use `out = bytearray()` and loop `for ch in text: cp = ord(ch)`.",
            "Extend `out` with the 1..4 byte values for `cp` and return `bytes(out)`.",
        ),
        starter_code=(
            "def encode_utf8(text: str) -> bytes:\n"
            '    """Encode any Python str into UTF-8 bytes from first principles."""\n'
            "    out = bytearray()\n"
            "    # TODO: encode ord(ch) for each character in `text`\n"
            "    return bytes(out)\n"
        ),
        solution_code=(
            "def encode_utf8(text: str) -> bytes:\n"
            '    """Encode any Python str into UTF-8 bytes from first principles."""\n'
            "    out = bytearray()\n"
            "    for ch in text:\n"
            "        cp = ord(ch)\n"
            "        if cp <= 0x7F:\n"
            "            out.append(cp)\n"
            "        elif cp <= 0x7FF:\n"
            "            out.extend((0xC0 | (cp >> 6), 0x80 | (cp & 0x3F)))\n"
            "        elif cp <= 0xFFFF:\n"
            "            out.extend((0xE0 | (cp >> 12), 0x80 | ((cp >> 6) & 0x3F), 0x80 | (cp & 0x3F)))\n"
            "        else:\n"
            "            out.extend((0xF0 | (cp >> 18), 0x80 | ((cp >> 12) & 0x3F), 0x80 | ((cp >> 6) & 0x3F), 0x80 | (cp & 0x3F)))\n"
            "    return bytes(out)\n"
        ),
        default_live_input="Hi café 中 🦀!",
        verifier=_verify_utf8_3,
    ),
    QuestLevel(
        number=4,
        key="utf8_roles",
        title="L4: Self-Synchronizing Byte Roles",
        fn_name="classify_utf8_byte",
        idea=(
            "UTF-8 is self-synchronizing: inspecting ANY single byte tells you its role and expected "
            "sequence length! Return `('ascii', 1)` for 0x00..0x7F, `('cont', 0)` for 0x80..0xBF, "
            "`('lead2', 2)` for 0xC2..0xDF, `('lead3', 3)` for 0xE0..0xEF, `('lead4', 4)` for 0xF0..0xF4, "
            "and `('invalid', -1)` for 0xC0, 0xC1, 0xF5..0xFF."
        ),
        hints=(
            "Notice why 0xC0, 0xC1, and 0xF5..0xFF are invalid: 0xC0..0xC1 can only produce overlong ASCII, and 0xF5+ exceeds 0x10FFFF.",
            "Clean chained comparisons (`0x00 <= byte <= 0x7F`, `0x80 <= byte <= 0xBF`, ...) make this super readable!",
        ),
        starter_code=(
            "def classify_utf8_byte(byte: int) -> tuple[str, int]:\n"
            '    """Classify a byte 0..255 into (role, expected_length)."""\n'
            "    # TODO: return ('ascii', 1), ('cont', 0), ('lead2', 2), ('lead3', 3), ('lead4', 4), or ('invalid', -1)\n"
            "    return ('invalid', -1)\n"
        ),
        solution_code=(
            "def classify_utf8_byte(byte: int) -> tuple[str, int]:\n"
            '    """Classify a byte 0..255 into (role, expected_length)."""\n'
            "    if 0x00 <= byte <= 0x7F:\n"
            "        return ('ascii', 1)\n"
            "    if 0x80 <= byte <= 0xBF:\n"
            "        return ('cont', 0)\n"
            "    if 0xC2 <= byte <= 0xDF:\n"
            "        return ('lead2', 2)\n"
            "    if 0xE0 <= byte <= 0xEF:\n"
            "        return ('lead3', 3)\n"
            "    if 0xF0 <= byte <= 0xF4:\n"
            "        return ('lead4', 4)\n"
            "    return ('invalid', -1)\n"
        ),
        default_live_input="Aé🦀",
        verifier=_verify_utf8_4,
    ),
    QuestLevel(
        number=5,
        key="utf8_unpack",
        title="L5: Decode & Security Validation",
        fn_name="decode_codepoint",
        idea=(
            "Unpack a 1..4 byte sequence back into an integer codepoint—AND enforce RFC 3629 security: "
            "1) reject bad continuation bytes `(b & 0xC0) != 0x80`, 2) reject **overlong** encodings "
            "(like `[0xC0, 0xAF]` for `'/'`), 3) reject UTF-16 surrogates (`0xD800..0xDFFF`) and `> 0x10FFFF`!"
        ),
        hints=(
            "Mask out the lead prefix (`b0 & 0x1F` for 2B, `b0 & 0x0F` for 3B, `b0 & 0x07` for 4B) and shift left by 6 for each `(b & 0x3F)` continuation.",
            "Verify minimal range: `if (n == 2 and cp < 0x80) or (n == 3 and cp < 0x800) or (n == 4 and cp < 0x10000): raise ValueError(...)`.",
        ),
        starter_code=(
            "def decode_codepoint(seq: list[int]) -> int:\n"
            '    """Decode a 1..4 byte UTF-8 sequence into its codepoint, raising ValueError if invalid."""\n'
            "    if not seq:\n"
            '        raise ValueError("Empty sequence")\n'
            "    # TODO: validate lead & continuation bytes, unpack bits, reject overlong & surrogates\n"
            "    raise ValueError('Not implemented')\n"
        ),
        solution_code=(
            "def decode_codepoint(seq: list[int]) -> int:\n"
            '    """Decode a 1..4 byte UTF-8 sequence into its codepoint, raising ValueError if invalid."""\n'
            "    n = len(seq)\n"
            "    if n == 1 and 0 <= seq[0] <= 0x7F:\n"
            "        return seq[0]\n"
            "    if n not in (2, 3, 4):\n"
            '        raise ValueError("Invalid sequence length")\n'
            "    b0 = seq[0]\n"
            "    if (n == 2 and not (0xC2 <= b0 <= 0xDF)) or (n == 3 and not (0xE0 <= b0 <= 0xEF)) or (n == 4 and not (0xF0 <= b0 <= 0xF4)):\n"
            '        raise ValueError("Invalid leading byte")\n'
            "    for b in seq[1:]:\n"
            "        if (b & 0xC0) != 0x80:\n"
            '            raise ValueError("Invalid continuation byte")\n'
            "    mask = (0x1F, 0x0F, 0x07)[n - 2]\n"
            "    cp = b0 & mask\n"
            "    for b in seq[1:]:\n"
            "        cp = (cp << 6) | (b & 0x3F)\n"
            "    if (n == 2 and cp < 0x80) or (n == 3 and cp < 0x800) or (n == 4 and cp < 0x10000):\n"
            '        raise ValueError("Overlong UTF-8 encoding")\n'
            "    if (0xD800 <= cp <= 0xDFFF) or cp > 0x10FFFF:\n"
            '        raise ValueError("Illegal surrogate or out-of-range codepoint")\n'
            "    return cp\n"
        ),
        default_live_input="🦀",
        verifier=_verify_utf8_5,
    ),
    QuestLevel(
        number=6,
        key="utf8_decode_str",
        title="L6: Resilient UTF-8 Byte Decoder",
        fn_name="decode_utf8",
        idea=(
            "Decode an arbitrary `bytes` buffer left-to-right without calling `.decode('utf-8')`. "
            "Valid sequences become `chr(cp)`. On an invalid/truncated byte sequence, emit `'\\ufffd'` "
            "and consume maximal trailing continuation bytes `(b & 0xC0) == 0x80` so recovery stays clean!"
        ),
        hints=(
            "At index `i`: if `data[i] <= 0x7F`, append `chr(data[i])` and `i += 1`.",
            "For multi-byte leads (`0xC2..0xF4`), try validating `data[i : i + expected_len]`. If valid, append `chr(cp)` and `i += expected_len`; else emit `'\\ufffd'`, `i += 1`, and skip any immediate `(data[i] & 0xC0) == 0x80`.",
        ),
        starter_code=(
            "def decode_utf8(data: bytes) -> str:\n"
            '    """Decode `data` as UTF-8 from scratch, replacing invalid bytes with \\ufffd."""\n'
            "    out: list[str] = []\n"
            "    i = 0\n"
            "    # TODO: walk `data` left-to-right, validating 1..4 byte sequences\n"
            '    return "".join(out)\n'
        ),
        solution_code=(
            "def decode_utf8(data: bytes) -> str:\n"
            '    """Decode `data` as UTF-8 from scratch, replacing invalid bytes with \\ufffd."""\n'
            "    out: list[str] = []\n"
            "    i = 0\n"
            "    n = len(data)\n"
            "    while i < n:\n"
            "        b0 = data[i]\n"
            "        if b0 <= 0x7F:\n"
            "            out.append(chr(b0))\n"
            "            i += 1\n"
            "            continue\n"
            "        expected = 2 if 0xC2 <= b0 <= 0xDF else 3 if 0xE0 <= b0 <= 0xEF else 4 if 0xF0 <= b0 <= 0xF4 else 0\n"
            "        if expected and i + expected <= n:\n"
            "            seq = data[i : i + expected]\n"
            "            if all((b & 0xC0) == 0x80 for b in seq[1:]):\n"
            "                cp = b0 & (0x1F, 0x0F, 0x07)[expected - 2]\n"
            "                for b in seq[1:]:\n"
            "                    cp = (cp << 6) | (b & 0x3F)\n"
            "                min_cp = (0x80, 0x800, 0x10000)[expected - 2]\n"
            "                if min_cp <= cp <= 0x10FFFF and not (0xD800 <= cp <= 0xDFFF):\n"
            "                    out.append(chr(cp))\n"
            "                    i += expected\n"
            "                    continue\n"
            "        out.append('\\ufffd')\n"
            "        i += 1\n"
            "        if expected:\n"
            "            while i < n and (data[i] & 0xC0) == 0x80:\n"
            "                i += 1\n"
            '    return "".join(out)\n'
        ),
        default_live_input="Hi café 中 🦀!",
        verifier=_verify_utf8_6,
    ),
    QuestLevel(
        number=7,
        key="utf8_stream",
        title="L7: Streaming UTF-8 State Machine",
        fn_name="StreamingUtf8Decoder",
        idea=(
            "This is the exact state machine behind LLM token streaming (`StreamingDecoder`)! "
            "When `push(chunk)` receives an incomplete valid prefix like `[0xF0, 0x9F]` (half of '🦀'), "
            "keep it buffered in `self._buf` and return `''` until the remaining continuation bytes arrive. "
            "On `flush()`, turn any leftover incomplete bytes into `'\\ufffd'`."
        ),
        hints=(
            "Append `chunk` to `self._buf = bytearray()`. Walk `i = 0` while `i < len(buf)`: if a valid lead byte needs `expected` bytes and `i + expected > len(buf)`, `break` and keep `buf[i:]`!",
            "If `expected` bytes are present (or invalid byte encountered), decode `chr(cp)` or emit `'\\ufffd'` and advance `i`, then set `del self._buf[:i]`.",
        ),
        starter_code=(
            "class StreamingUtf8Decoder:\n"
            '    """Incremental UTF-8 decoder that buffers split multi-byte characters."""\n\n'
            "    def __init__(self) -> None:\n"
            "        self._buf = bytearray()\n\n"
            "    def push(self, chunk: bytes) -> str:\n"
            "        # TODO: append chunk, decode complete characters, leave incomplete valid prefix in self._buf\n"
            '        return ""\n\n'
            "    def flush(self) -> str:\n"
            "        # TODO: if self._buf is non-empty, clear it and return '\\ufffd'\n"
            '        return ""\n'
        ),
        solution_code=(
            "class StreamingUtf8Decoder:\n"
            '    """Incremental UTF-8 decoder that buffers split multi-byte characters."""\n\n'
            "    def __init__(self) -> None:\n"
            "        self._buf = bytearray()\n\n"
            "    def push(self, chunk: bytes) -> str:\n"
            "        self._buf.extend(chunk)\n"
            "        out: list[str] = []\n"
            "        i = 0\n"
            "        n = len(self._buf)\n"
            "        while i < n:\n"
            "            b0 = self._buf[i]\n"
            "            if b0 <= 0x7F:\n"
            "                out.append(chr(b0))\n"
            "                i += 1\n"
            "                continue\n"
            "            expected = 2 if 0xC2 <= b0 <= 0xDF else 3 if 0xE0 <= b0 <= 0xEF else 4 if 0xF0 <= b0 <= 0xF4 else 0\n"
            "            if expected == 0:\n"
            "                out.append('\\ufffd')\n"
            "                i += 1\n"
            "                continue\n"
            "            if i + expected > n:\n"
            "                # Wait: verify buffered continuation bytes so far are valid before buffering.\n"
            "                if all((b & 0xC0) == 0x80 for b in self._buf[i + 1 :]):\n"
            "                    break\n"
            "                out.append('\\ufffd')\n"
            "                i += 1\n"
            "                while i < n and (self._buf[i] & 0xC0) == 0x80:\n"
            "                    i += 1\n"
            "                continue\n"
            "            seq = self._buf[i : i + expected]\n"
            "            if all((b & 0xC0) == 0x80 for b in seq[1:]):\n"
            "                cp = b0 & (0x1F, 0x0F, 0x07)[expected - 2]\n"
            "                for b in seq[1:]:\n"
            "                    cp = (cp << 6) | (b & 0x3F)\n"
            "                min_cp = (0x80, 0x800, 0x10000)[expected - 2]\n"
            "                if min_cp <= cp <= 0x10FFFF and not (0xD800 <= cp <= 0xDFFF):\n"
            "                    out.append(chr(cp))\n"
            "                    i += expected\n"
            "                    continue\n"
            "            out.append('\\ufffd')\n"
            "            i += 1\n"
            "            while i < n and (self._buf[i] & 0xC0) == 0x80:\n"
            "                i += 1\n"
            "        del self._buf[:i]\n"
            '        return "".join(out)\n\n'
            "    def flush(self) -> str:\n"
            "        if not self._buf:\n"
            '            return ""\n'
            "        self._buf.clear()\n"
            '        return "\\ufffd"\n'
        ),
        default_live_input="Hi 🦀!",
        verifier=_verify_utf8_7,
    ),
)
