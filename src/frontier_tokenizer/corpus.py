"""
Standard, realistic, and pedagogical corpora for Frontier Tokenizer.

Provides:
- ``get_tiny_corpus()``: Classic 3-word pedagogical corpus (``low`` x5, ``lower`` x2,
  ``newest`` x6) where every single pair count and BPE merge can be verified by hand.
- ``get_realistic_corpus()``: Built-in multi-domain sample (prose, code, JSON, UTF-8).
- ``download_standard_corpus()``: Downloads and caches real standard NLP corpora
  (WikiText-2 ~10.8 MB or TinyShakespeare ~1.1 MB) locally for realistic
  OpenAI-style subword vocabularies.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

StandardCorpusName = Literal["wikitext2", "shakespeare"]

STANDARD_CORPORA: dict[str, dict[str, str]] = {
    "wikitext2": {
        "filename": "wikitext2_train.txt",
        "url": "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt",
        "description": "WikiText-2 training split (~10.8 MB of Wikipedia articles)",
    },
    "shakespeare": {
        "filename": "tiny_shakespeare.txt",
        "url": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        "description": "TinyShakespeare (~1.1 MB of Shakespeare plays)",
    },
}

TINY_CORPUS_DOCS: tuple[str, ...] = (
    "low low low low low",
    "lower lower",
    "newest newest newest newest newest newest",
)

REALISTIC_DOCUMENTS: tuple[str, ...] = (
    (
        "Modern large language models do not read characters or words directly. "
        "Instead, a tokenizer converts raw UTF-8 text into a compact sequence of integer "
        "token IDs drawn from a fixed vocabulary. When you type a prompt, the tokenizer "
        "runs once on the CPU to encode your text, and the Transformer only ever operates "
        "inside integer token space until bytes are streamed back to your screen."
    ),
    (
        "Why did Byte-Level BPE become the frontier standard across GPT-4, GPT-4o, "
        "Llama 3, and Claude-class stacks? Earlier word-level vocabularies broke whenever "
        "they encountered a typo, a rare technical term, or an unseen emoji, emitting an "
        "<unk> token that destroyed information. By anchoring the base vocabulary to all "
        "256 raw byte values from 0 to 255, every possible string is representable without loss."
    ),
    (
        "Before any statistical merges are learned, Unicode-aware regular expressions "
        "partition text into isolated chunks. This pre-tokenization step prevents BPE from "
        "gluing trailing punctuation onto common nouns—avoiding wasteful duplicates like "
        "'dog.', 'dog!', and 'dog?'—while capping digits to one-to-three-character groups "
        "so arithmetic models observe consistent numerical boundaries."
    ),
    (
        "During training, naive BPE rescans the entire corpus on every single merge, "
        "which scales quadratically and quickly becomes unusable beyond a few megabytes. "
        "A frontier trainer collapses identical pre-tokenized chunks into a frequency table, "
        "stores each unique word as a doubly-linked array of symbol IDs, and maintains an "
        "inverted index mapping each adjacent pair to only the words that contain it."
    ),
    (
        "I don't think we've ever seen a clearer example of how compression shapes intelligence. "
        "If you're wondering why some languages cost three times as many tokens per sentence, "
        "it's because every domain competes for the same fixed vocabulary budget."
    ),
    (
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class TokenChunk:\n"
        "    text: str\n"
        "    count: int\n\n"
        "def compute_compression_ratio(texts: list[str], token_ids: list[int]) -> float:\n"
        "    total_bytes = sum(len(item.encode('utf-8')) for item in texts)\n"
        "    return total_bytes / len(token_ids) if token_ids else 0.0\n"
    ),
    (
        '{"request_id": "req_94821", "model": "frontier-v1", "status": 200, '
        '"usage": {"prompt_tokens": 128, "completion_tokens": 512}}\n'
        "Multilingual: café naïve résumé 東京の天気 现代大语言模型 مرحبا Привет 🦀 🧪 🚀\n"
    ),
)


@dataclass(frozen=True)
class CorpusProfile:
    """Summary statistics for a text corpus."""

    num_documents: int
    total_chars: int
    total_bytes: int
    unique_words: int


def default_data_dir() -> Path:
    """Return local ``./data`` if in repo checkout, else ``~/.cache/frontier_tokenizer``."""
    repo_data = Path(__file__).resolve().parents[2] / "data"
    if repo_data.exists():
        return repo_data
    return Path.home() / ".cache" / "frontier_tokenizer"


def get_tiny_corpus() -> list[str]:
    """Return the classic 3-word pedagogical corpus (5x 'low', 2x 'lower', 6x 'newest')."""
    return list(TINY_CORPUS_DOCS)


def get_realistic_corpus(*, repeat: int = 4) -> list[str]:
    """Return the built-in multi-domain sample corpus (no network required)."""
    if repeat < 1:
        raise ValueError("repeat must be >= 1")
    return list(REALISTIC_DOCUMENTS) * repeat


def load_local_standard_corpus(
    name: StandardCorpusName = "wikitext2",
    *,
    data_dir: str | Path | None = None,
) -> list[str] | None:
    """Load a cached standard corpus from disk if present, else return ``None``."""
    if name not in STANDARD_CORPORA:
        raise ValueError(f"Unknown standard corpus {name!r}")
    base = Path(data_dir) if data_dir is not None else default_data_dir()
    path = base / STANDARD_CORPORA[name]["filename"]
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    return [line for line in text.splitlines() if line.strip()]


def download_standard_corpus(
    name: StandardCorpusName = "wikitext2",
    *,
    data_dir: str | Path | None = None,
    timeout: float = 30.0,
) -> tuple[list[str], Path]:
    """
    Download (if not already cached) and load a standard public NLP corpus.

    Supported corpora:
    - ``"wikitext2"``: WikiText-2 training set (~10.8 MB Wikipedia text)
    - ``"shakespeare"``: TinyShakespeare (~1.1 MB)
    """
    if name not in STANDARD_CORPORA:
        raise ValueError(f"Unknown standard corpus {name!r}; expected one of {list(STANDARD_CORPORA)}")
    spec = STANDARD_CORPORA[name]
    base = Path(data_dir) if data_dir is not None else default_data_dir()
    base.mkdir(parents=True, exist_ok=True)
    path = base / spec["filename"]
    if not path.exists():
        with urllib.request.urlopen(spec["url"], timeout=timeout) as resp:
            raw = resp.read()
        path.write_bytes(raw)
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [line for line in text.splitlines() if line.strip()]
    return lines, path


def get_standard_or_fallback_corpus(
    name: StandardCorpusName = "wikitext2",
    *,
    allow_download: bool = False,
) -> tuple[list[str], str]:
    """
    Load a standard corpus if cached (or download if permitted), falling back
    to the built-in multi-domain corpus (plus code/multilingual samples).
    """
    docs = load_local_standard_corpus(name)
    if docs is None and allow_download:
        docs, _ = download_standard_corpus(name)
    if docs is not None:
        # Mix in a small slice of code & emoji samples so realistic BPE also learns code/Unicode patterns.
        mixed = docs + list(REALISTIC_DOCUMENTS[-2:]) * 10
        return mixed, f"Standard Corpus ({name}, {len(docs):,} lines)"
    return get_realistic_corpus(repeat=4), "Built-in Realistic Sample (~29 KB)"


def summarize_corpus(docs: list[str]) -> CorpusProfile:
    """Compute basic byte, character, and whitespace-word counts for ``docs``."""
    total_chars = sum(len(d) for d in docs)
    total_bytes = sum(len(d.encode("utf-8")) for d in docs)
    unique_words = len({w for d in docs for w in d.split()})
    return CorpusProfile(
        num_documents=len(docs),
        total_chars=total_chars,
        total_bytes=total_bytes,
        unique_words=unique_words,
    )
