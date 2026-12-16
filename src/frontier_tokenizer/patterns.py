"""
Pre-tokenization regex patterns used by modern frontier LLMs.

Why pre-tokenize before BPE?
-----------------------------
Without pre-tokenization, BPE would happily merge across word, number, and
punctuation boundaries—for example creating tokens like ``"dog."``, ``"dog!"``,
``"dog?"``, or ``"123456"``. That wastes precious vocabulary slots on redundant
punctuation variants and harms arithmetic/generalization.

Modern frontier tokenizers (GPT-4 ``cl100k_base``, GPT-4o ``o200k_base``, Llama 3)
first split text into non-overlapping chunks using Unicode-aware regular
expressions (requiring the ``regex`` library for ``\\p{L}``, ``\\p{N}``, etc.),
and only allow BPE merges *inside* each chunk.
"""

from __future__ import annotations

import regex

# GPT-2 (2019): Original byte-level BPE pre-tokenization pattern.
# Limitations compared to modern patterns:
# - Merges arbitrary-length digits (\p{N}+), hurting multi-digit arithmetic.
# - Case-insensitive contractions aren't handled (only lowercase 's, 't, ...).
# - Doesn't split CamelCase or handle trailing CRLF runs as cleanly.
GPT2_PATTERN: str = (
    r"'(?:[sdmt]|ll|ve|re)"
    r"| ?\p{L}+"
    r"| ?\p{N}+"
    r"| ?[^\s\p{L}\p{N}]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# GPT-4 / Llama-3 style (cl100k_base, 2023):
# Key frontier upgrades:
# 1. Case-insensitive contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
# 2. Digit chunking (\p{N}{1,3}): caps numbers to 1-3 digit tokens so models
#    see consistent digit groupings for math & dates.
# 3. Leading non-letter/non-number char attached to words [^\r\n\p{L}\p{N}]?\p{L}+
#    so " hello" becomes one chunk (space + word), saving tokens on English prose.
# 4. Separate newline handling (\s*[\r\n]+) so indentation/newlines stay clean.
CL100K_PATTERN: str = "|".join(
    [
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
        r"[^\r\n\p{L}\p{N}]?\p{L}+",
        r"\p{N}{1,3}",
        r" ?[^\s\p{L}\p{N}]+[\r\n]*",
        r"\s*[\r\n]+",
        r"\s+(?!\S)",
        r"\s+",
    ]
)

# GPT-4o / o1 / o3 style (o200k_base, 2024+):
# Key frontier upgrades over cl100k:
# 1. Distinguishes Unicode uppercase/titlecase (\p{Lu}\p{Lt}) from lowercase (\p{Ll})
#    plus combining marks (\p{M}) so CamelCase and mixed-script text tokenize cleanly
#    (e.g., "camelCase" -> "camel" + "Case", preserving subword morphology).
# 2. Allows '/' in punctuation-newline runs [\r\n/]* for cleaner code/URL paths.
# 3. Preserves 1-3 digit chunking (\p{N}{1,3}) and careful whitespace boundaries.
O200K_PATTERN: str = "|".join(
    [
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"\p{N}{1,3}",
        r" ?[^\s\p{L}\p{N}]+[\r\n/]*",
        r"\s*[\r\n]+",
        r"\s+(?!\S)",
        r"\s+",
    ]
)

PATTERNS: dict[str, str] = {
    "gpt2": GPT2_PATTERN,
    "cl100k": CL100K_PATTERN,
    "o200k": O200K_PATTERN,
}


def compile_pattern(pattern_or_name: str = "o200k") -> tuple[str, regex.Pattern[str]]:
    """Resolve a named frontier pattern (e.g. ``'o200k'``) or custom regex string."""
    pattern_str = PATTERNS.get(pattern_or_name, pattern_or_name)
    return pattern_str, regex.compile(pattern_str)
