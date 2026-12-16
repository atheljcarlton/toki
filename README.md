<p align="center">
  <img src="assets/banner.png" alt="toki pixel-art banner" width="420" />
</p>

<h1 align="center">toki</h1>

<p align="center">
  <em>A Byte-Level BPE tokenizer and interactive desktop lab.</em>
</p>

<p align="center">
  <code>python 3.11+</code> · <code>byte-level bpe</code> · <code>o200k regex</code> · <code>native desktop lab</code> · <code>mit</code>
</p>

---

**toki** implements a Byte-Level BPE tokenization pipeline—raw UTF-8 bytes (`0..255`), Unicode-aware regex pre-tokenization, indexed max-heap BPE training, $O(n \log n)$ min-heap rank encoding, special-token handling, and incremental streaming UTF-8 decoding—paired with native desktop apps to inspect every step live.

<p align="center">
  <img src="assets/preview.png" alt="toki Live BPE Trainer Studio in use" width="820" />
</p>

<p align="center">
  <img src="assets/visual_count.png" alt="toki Visual Count Mode showing live corpus tokenization and pair frequency histogram" width="820" />
</p>

---

### What's Inside

- **Live BPE Trainer Studio** (`toki`): Includes **58.4MB Fast** mode (starts from 256 bytes on WikiText-2 + TinyStories + CPython code, live max-heap pair frequencies, variable rate `1/s` to `MAX`, pause & tokenize anytime) and **Visual Count** mode (watch the training corpus rendered as live token pills, see adjacent pairs increment a live histogram chunk-by-chunk, highlight the winning pair green, mint it into the vocabulary, and re-tokenize the corpus in-place).
- **Step-by-Step Execution Lab** (`toki-lab`): Calm dark-slate visualizer with two modes (**Tiny Trace** for exact hand-verifiable math on `'low'`/`'lower'`/`'newest'`, and **Realistic** on WikiText-2), linear `01 → 12` control-flow tracking, live variable bindings, and recursive `Trace to raw bytes` token trees.
- **Two 7-Level Coding Quests** (`toki-quest` & `toki-utf8`): Interactive "build your own" Python challenges with progressive hints, automated tests, and live visual sandboxes—covering both **Byte-Level BPE** and **RFC 3629 UTF-8 encoding/streaming**.
- **Clean Python Library** (`frontier_tokenizer`): Exact indexed training (`train_bpe == train_bpe_naive`), LRU-cached $O(n \log n)$ chunk encoding, `allowed_special` security checks, `StreamingDecoder` for split multi-byte emojis, and evaluation metrics.

---

### Quickstart

```bash
uv sync

uv run toki          # Live BPE Trainer Studio (pause, adjust rate, tokenize live)
uv run toki-lab      # Step-by-step execution lab (Tiny Trace + WikiText-2)
uv run toki-quest    # 7-level "Code Your Own Tokenizer" quest
uv run toki-utf8     # 7-level "Code Your Own UTF-8 Encoder" quest
```

> **Note:** On first launch in realistic/live modes, optional standard datasets (`WikiText-2`, `TinyStories`, `CPython` code slice) are cached under `./data/` (gitignored). The library also includes built-in fallback corpora and `download_standard_corpus("wikitext2" | "shakespeare")`.

---

### Python API

```python
from frontier_tokenizer import FrontierTokenizer, evaluate_tokenizer, get_standard_or_fallback_corpus

corpus, _ = get_standard_or_fallback_corpus("wikitext2", allow_download=True)
tok, stats = FrontierTokenizer.train(
    corpus,
    vocab_size=16_384,
    pattern="o200k",
    special_tokens=["<|im_start|>", "<|im_end|>"],
)

ids = tok.encode("<|im_start|>user\nimplementation camelCaseVar 12345 🦀!<|im_end|>", allowed_special="all")
assert tok.decode(ids) == "<|im_start|>user\nimplementation camelCaseVar 12345 🦀!<|im_end|>"

print(evaluate_tokenizer(tok, "Modern frontier tokenizers compress code and prose cleanly."))
```

---

### Architecture

| Module | Purpose |
| :--- | :--- |
| [`patterns.py`](src/frontier_tokenizer/patterns.py) | `O200K_PATTERN`, `CL100K_PATTERN`, `GPT2_PATTERN` Unicode pre-tokenizers |
| [`trainer.py`](src/frontier_tokenizer/trainer.py) | Indexed doubly-linked + lazy max-heap BPE trainer & naive reference |
| [`tokenizer.py`](src/frontier_tokenizer/tokenizer.py) | $O(n \log n)$ min-heap encoder, LRU cache, special-token guard, JSON save/load |
| [`streaming.py`](src/frontier_tokenizer/streaming.py) | `StreamingDecoder` buffering split multi-byte UTF-8 sequences |
| [`metrics.py`](src/frontier_tokenizer/metrics.py) | `bytes_per_token`, `fertility`, `byte_fallback_rate`, boundary formatting |
| [`corpus.py`](src/frontier_tokenizer/corpus.py) | Tiny exact-math corpus, multi-domain mix, and standard dataset downloader |
| [`live_session.py`](src/frontier_tokenizer/live_session.py) | Stateful incremental BPE engine for live training & mid-run tokenization |
| [`visual_session.py`](src/frontier_tokenizer/visual_session.py) | 4-phase animated corpus-counting & re-tokenization engine |
| [`live_trainer_ui.py`](src/frontier_tokenizer/live_trainer_ui.py) | Native desktop Live BPE Trainer Studio (Fast + Visual Count modes) |
| [`desktop_ui.py`](src/frontier_tokenizer/desktop_ui.py) | Step-by-step execution lab + Tokenizer Quest + UTF-8 Quest |
| [`levels.py`](src/frontier_tokenizer/levels.py) & [`utf8_levels.py`](src/frontier_tokenizer/utf8_levels.py) | 7-level BPE & UTF-8 interactive coding challenges |

---

### Tests

```bash
uv run pytest -v
```
