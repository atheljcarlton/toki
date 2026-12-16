"""
Uncluttered Live BPE Trainer Studio ("Frontier Live BPE").

Starts from scratch at raw UTF-8 bytes (IDs 0..255), trains live on a large
multi-domain corpus (WikiText-2 + TinyStories + CPython code, ~58.4 MB / 13.3M
chunks), displays real-time adjacent-pair frequency statistics and winning
merges, lets you speed up or slow down the merge rate, and lets you pause at
any moment to type text and see how the current partial vocabulary tokenizes it.

Launch with:
    uv run frontier-tokenizer-live
"""

from __future__ import annotations

import threading
import time
import tkinter as tk
from typing import Any

from frontier_tokenizer.desktop_ui import (
    C_AMBER,
    C_AMBER_BG,
    C_BG,
    C_BORDER,
    C_CTRL,
    C_DIM,
    C_MUTED,
    C_PANEL,
    C_TEAL,
    C_TEAL_BG,
    C_TEAL_BORDER,
    C_TEXT,
    FlatButton,
    _enable_windows_polish,
)
from frontier_tokenizer.live_session import LiveBPESession, LiveMergeEvent, PairStat
from frontier_tokenizer.visual_session import VisualCountSession

C_GREEN_BG = "#14532d"
C_GREEN = "#4ade80"
C_CYAN = "#22d3ee"
C_CYAN_BG = "#0e3a4a"

SPEED_PRESETS: list[tuple[str, int, int]] = [
    # (label, merges_per_tick, tick_delay_ms)
    ("1/s", 1, 1000),
    ("5/s", 1, 200),
    ("25/s", 1, 40),
    ("100/s", 4, 40),
    ("500/s", 20, 40),
    ("MAX", -1, 25),  # -1 = time-budgeted burst (~25ms per frame)
]

SAMPLES: dict[str, str] = {
    "English": (
        "Modern large language models use Byte-Level BPE tokenizers to turn "
        "arbitrary text into compact integer token IDs without losing information."
    ),
    "Python": (
        "def attention(query, key, value):\n"
        "    return softmax(query @ key.T) @ value"
    ),
    "Camel+Digits": "implementation camelCaseParser HTTPRequest 1234567!",
    "Unicode+Emoji": "Multilingual: café naïve 東京 现代模型 🦀 🧪!",
}


class LiveTrainerApp:
    """Focused 3-pane live BPE trainer and interactive tokenization playground."""

    def __init__(
        self,
        root: tk.Tk,
        *,
        session: LiveBPESession | None = None,
        target_vocab_size: int = 32_768,
    ) -> None:
        self.root = root
        self.root.title("Frontier Live BPE — Train From Scratch & Tokenize")
        self.root.configure(bg=C_BG)
        self.root.geometry("1460x880")
        self.root.minsize(1120, 720)
        _enable_windows_polish(self.root)

        self.mono = ("Consolas", 10)
        self.mono_sm = ("Consolas", 9)
        self.mono_lg = ("Consolas", 11, "bold")
        self.ui_font = ("Segoe UI", 9)

        self.target_vocab_size = target_vocab_size
        self.session: LiveBPESession | None = session
        self.visual_session: VisualCountSession = VisualCountSession()
        self.mode: str = "fast"  # "fast" | "visual"
        self.last_event: LiveMergeEvent | None = None
        self.playing: bool = False
        self.tick_after_id: str | None = None
        self.speed_idx: int = 2  # default 25/s
        self.measured_rate: float = 0.0
        self.selected_chip_id: int | None = None

        self._build_layout()
        self._bind_keys()
        self._apply_mode_layout()

        if self.session is None:
            self._load_corpus_async()
        else:
            self._on_session_ready()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build_layout(self) -> None:
        # Top Transport & Corpus Bar
        top = tk.Frame(self.root, bg=C_PANEL, height=44, highlightthickness=1, highlightbackground=C_BORDER)
        top.pack(side="top", fill="x")
        top.pack_propagate(False)

        left = tk.Frame(top, bg=C_PANEL)
        left.pack(side="left", padx=12, fill="y")

        logo = tk.Canvas(left, width=14, height=14, bg=C_PANEL, highlightthickness=0)
        logo.create_rectangle(1, 1, 6, 6, fill=C_TEAL, outline="")
        logo.create_rectangle(8, 1, 13, 6, fill="#60a5fa", outline="")
        logo.create_rectangle(1, 8, 6, 13, fill="#818cf8", outline="")
        logo.create_rectangle(8, 8, 13, 13, fill=C_TEAL_BG, outline=C_TEAL)
        logo.pack(side="left", pady=14)

        tk.Label(
            left, text="Frontier Live BPE", bg=C_PANEL, fg="#f1f5f9", font=("Segoe UI", 11, "bold")
        ).pack(side="left", padx=(7, 10))

        self.mode_fast_btn = FlatButton(left, "58.4MB Fast", lambda: self._set_mode("fast"), active=True)
        self.mode_fast_btn.pack(side="left", padx=2, pady=8)
        self.mode_visual_btn = FlatButton(left, "Visual Count", lambda: self._set_mode("visual"))
        self.mode_visual_btn.pack(side="left", padx=2, pady=8)

        tk.Frame(left, bg=C_BORDER, width=1).pack(side="left", fill="y", padx=8, pady=9)

        self.play_btn = FlatButton(left, "Play", self._toggle_play, active=False)
        self.play_btn.pack(side="left", padx=2, pady=8)
        self.step_btn = FlatButton(left, "Step +1", self._step_one)
        self.step_btn.pack(side="left", padx=2, pady=8)
        self.round_btn = FlatButton(left, "Finish Merge", self._step_full_round)
        self.reset_btn = FlatButton(left, "Reset (256)", self._reset_session)
        self.reset_btn.pack(side="left", padx=2, pady=8)

        tk.Frame(left, bg=C_BORDER, width=1).pack(side="left", fill="y", padx=10, pady=9)
        tk.Label(left, text="RATE:", bg=C_PANEL, fg=C_DIM, font=("Consolas", 8, "bold")).pack(side="left", padx=(0, 4))

        self.speed_btns: list[FlatButton] = []
        for idx, (lbl, _, _) in enumerate(SPEED_PRESETS):
            b = FlatButton(left, lbl, lambda i=idx: self._set_speed(i), active=(idx == self.speed_idx), padx=7, pady=3)
            b.pack(side="left", padx=2, pady=8)
            self.speed_btns.append(b)

        right = tk.Frame(top, bg=C_PANEL)
        right.pack(side="right", padx=14, fill="y")
        self.status_lbl = tk.Label(right, text="Loading corpus...", bg=C_PANEL, fg=C_TEAL, font=self.mono_sm)
        self.status_lbl.pack(side="right", pady=12)

        # Progress bar
        self.progress_canvas = tk.Canvas(self.root, bg="#060c12", height=4, highlightthickness=0)
        self.progress_canvas.pack(side="top", fill="x")
        self.progress_canvas.bind("<Configure>", lambda _e: self._render_progress())

        # Corpus Info Strip
        info_bar = tk.Frame(self.root, bg="#0a131c", height=26, highlightthickness=1, highlightbackground=C_BORDER)
        info_bar.pack(side="top", fill="x")
        info_bar.pack_propagate(False)
        self.corpus_lbl = tk.Label(info_bar, text="Preparing word table...", bg="#0a131c", fg=C_MUTED, font=self.mono_sm, anchor="w", padx=14)
        self.corpus_lbl.pack(fill="both", expand=True)

        # Main 3-Pane Body
        body = tk.Frame(self.root, bg=C_BG)
        body.pack(side="top", fill="both", expand=True, padx=10, pady=10)
        body.columnconfigure(0, weight=13)
        body.columnconfigure(1, weight=9)
        body.columnconfigure(2, weight=11)
        body.rowconfigure(0, weight=1)

        # Pane 1: Visual Corpus (in Visual Count mode) + Adjacent Token Pair Histogram
        p1 = tk.Frame(body, bg=C_PANEL, highlightthickness=1, highlightbackground=C_BORDER)
        p1.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        self.corpus_vis_box = tk.Frame(p1, bg=C_PANEL)
        cv_head = tk.Frame(self.corpus_vis_box, bg=C_PANEL)
        cv_head.pack(fill="x", padx=10, pady=(8, 4))
        tk.Label(cv_head, text="CORPUS — LIVE TOKENS", bg=C_PANEL, fg=C_DIM, font=("Consolas", 8, "bold")).pack(side="left")
        self.corpus_phase_lbl = tk.Label(cv_head, text="", bg=C_PANEL, fg=C_CYAN, font=self.mono_sm)
        self.corpus_phase_lbl.pack(side="right")

        self.corpus_vis_canvas = tk.Canvas(self.corpus_vis_box, bg=C_BG, height=255, highlightthickness=1, highlightbackground=C_BORDER)
        self.corpus_vis_canvas.pack(fill="both", expand=True, padx=10, pady=(0, 6))
        self.corpus_vis_canvas.bind("<Configure>", lambda _e: self._render_visual_corpus())

        p1_head = tk.Frame(p1, bg=C_PANEL)
        p1_head.pack(fill="x", padx=10, pady=(8, 4))
        self.p1_title_lbl = tk.Label(p1_head, text="ADJACENT PAIR FREQUENCIES (MAX-HEAP)", bg=C_PANEL, fg=C_DIM, font=("Consolas", 8, "bold"))
        self.p1_title_lbl.pack(side="left")

        self.winner_banner = tk.Label(
            p1, text="Initializing...", bg=C_TEAL_BG, fg="#eefaf8", font=self.mono_sm,
            anchor="w", padx=10, pady=6, highlightthickness=1, highlightbackground=C_TEAL_BORDER
        )
        self.winner_banner.pack(fill="x", padx=10, pady=(2, 8))

        self.pairs_canvas = tk.Canvas(p1, bg=C_BG, highlightthickness=0)
        self.pairs_canvas.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.pairs_canvas.bind("<Configure>", lambda _e: self._render_pairs())

        # Pane 2: Live Vocabulary & Minted Merges
        p2 = tk.Frame(body, bg=C_PANEL, highlightthickness=1, highlightbackground=C_BORDER)
        p2.grid(row=0, column=1, sticky="nsew", padx=6)
        p2_head = tk.Frame(p2, bg=C_PANEL)
        p2_head.pack(fill="x", padx=10, pady=(8, 6))
        tk.Label(p2_head, text="VOCABULARY (256 -> TARGET)", bg=C_PANEL, fg=C_DIM, font=("Consolas", 8, "bold")).pack(side="left")
        self.vocab_count_lbl = tk.Label(p2_head, text="256", bg=C_PANEL, fg=C_TEAL, font=self.mono_sm)
        self.vocab_count_lbl.pack(side="right")

        search_row = tk.Frame(p2, bg=C_PANEL)
        search_row.pack(fill="x", padx=10, pady=(0, 6))
        tk.Label(search_row, text="FILTER:", bg=C_PANEL, fg=C_DIM, font=("Consolas", 8, "bold")).pack(side="left", padx=(0, 6))
        self.vocab_search = tk.Entry(
            search_row, bg=C_BG, fg=C_TEXT, insertbackground=C_TEAL, font=self.mono_sm,
            relief="flat", highlightthickness=1, highlightbackground=C_BORDER
        )
        self.vocab_search.pack(side="left", fill="x", expand=True)
        self.vocab_search.bind("<KeyRelease>", lambda _e: self._render_vocab())

        self.vocab_text = tk.Text(
            p2, bg=C_BG, fg=C_TEXT, font=self.mono_sm, relief="flat", wrap="none",
            padx=8, pady=6, state="disabled", cursor="arrow"
        )
        self.vocab_text.tag_configure("head", foreground=C_DIM)
        self.vocab_text.tag_configure("newest", background=C_TEAL_BG, foreground="#ffffff")
        self.vocab_text.tag_configure("id", foreground=C_TEAL)
        self.vocab_text.tag_configure("dim", foreground=C_MUTED)
        self.vocab_text.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        # Pane 3: Pause & Tokenize Live Playground
        p3 = tk.Frame(body, bg=C_PANEL, highlightthickness=1, highlightbackground=C_BORDER)
        p3.grid(row=0, column=2, sticky="nsew", padx=(6, 0))
        p3_head = tk.Frame(p3, bg=C_PANEL)
        p3_head.pack(fill="x", padx=10, pady=(8, 4))
        tk.Label(p3_head, text="LIVE TOKENIZER SANDBOX (TYPE ANYTIME)", bg=C_PANEL, fg=C_DIM, font=("Consolas", 8, "bold")).pack(side="left")

        sample_row = tk.Frame(p3, bg=C_PANEL)
        sample_row.pack(fill="x", padx=10, pady=(2, 6))
        for name in SAMPLES:
            FlatButton(sample_row, name, lambda n=name: self._set_sample(n), padx=7, pady=2).pack(side="left", padx=(0, 4))

        self.probe_box = tk.Text(
            p3, bg=C_BG, fg="#f8fafc", insertbackground=C_TEAL, font=self.mono,
            height=4, relief="flat", wrap="word", padx=10, pady=8,
            highlightthickness=1, highlightbackground=C_BORDER
        )
        self.probe_box.insert("1.0", SAMPLES["Camel+Digits"])
        self.probe_box.pack(fill="x", padx=10, pady=(0, 8))
        self.probe_box.bind("<KeyRelease>", lambda _e: self._render_live_tokenization())

        self.tok_metrics_lbl = tk.Label(
            p3, text="", bg=C_PANEL, fg=C_TEAL, font=self.mono_sm, anchor="w"
        )
        self.tok_metrics_lbl.pack(fill="x", padx=10, pady=(0, 6))

        self.tokens_canvas = tk.Canvas(p3, bg=C_BG, highlightthickness=1, highlightbackground=C_BORDER)
        self.tokens_canvas.pack(fill="both", expand=True, padx=10, pady=(0, 6))
        self.tokens_canvas.bind("<Configure>", lambda _e: self._render_live_tokenization())

        self.chip_detail_lbl = tk.Label(
            p3, text="Click any token chip above to inspect its ID & merge history.",
            bg=C_PANEL, fg=C_MUTED, font=self.mono_sm, anchor="w", pady=4
        )
        self.chip_detail_lbl.pack(fill="x", padx=10, pady=(0, 8))

    # ------------------------------------------------------------------
    # Session Loading & Controls
    # ------------------------------------------------------------------

    def _load_corpus_async(self) -> None:
        self._set_controls_enabled(False)

        def worker() -> None:
            sess = LiveBPESession.from_frontier_corpus(target_vocab_size=self.target_vocab_size)
            self.root.after(0, lambda: self._finish_load(sess))

        threading.Thread(target=worker, daemon=True).start()

    def _finish_load(self, sess: LiveBPESession) -> None:
        self.session = sess
        self._set_controls_enabled(True)
        self._on_session_ready()

    def _on_session_ready(self) -> None:
        assert self.session is not None
        s = self.session
        mb = s.total_bytes / 1_000_000
        self.corpus_lbl.configure(
            text=(
                f"CORPUS: {s.corpus_label}  |  {mb:.1f} MB ({s.total_bytes:,} bytes)  |  "
                f"{s.total_chunks:,} chunks -> {len(s.chunk_counts):,} unique  |  "
                f"init {s.init_seconds:.2f}s"
            )
        )
        self._render_all()

    def _set_controls_enabled(self, enabled: bool) -> None:
        for b in (self.play_btn, self.step_btn, self.reset_btn):
            b.set_disabled(not enabled)

    def _bind_keys(self) -> None:
        self.root.bind("<space>", self._on_space)
        self.root.bind("<Right>", self._on_right)

    def _is_typing(self) -> bool:
        return isinstance(self.root.focus_get(), (tk.Entry, tk.Text))

    def _on_space(self, _e: tk.Event) -> None:
        if not self._is_typing():
            self._toggle_play()

    def _on_right(self, _e: tk.Event) -> None:
        if not self._is_typing():
            self._step_one()

    def _set_speed(self, idx: int) -> None:
        self.speed_idx = idx
        for i, b in enumerate(self.speed_btns):
            b.set_active(i == idx)
        if self.playing:
            self._cancel_tick()
            self._schedule_tick()

    def _set_mode(self, mode: str) -> None:
        self._stop_play()
        self.mode = mode
        self.mode_fast_btn.set_active(mode == "fast")
        self.mode_visual_btn.set_active(mode == "visual")
        self._apply_mode_layout()
        self._render_all()

    def _apply_mode_layout(self) -> None:
        if self.mode == "visual":
            self.corpus_vis_box.pack(fill="x", before=self.winner_banner.master.winfo_children()[1])
            self.round_btn.pack(side="left", padx=2, pady=8, before=self.reset_btn)
            self.p1_title_lbl.configure(text="LIVE ADJACENT PAIR FREQUENCY HISTOGRAM")
        else:
            self.corpus_vis_box.pack_forget()
            self.round_btn.pack_forget()
            self.p1_title_lbl.configure(text="ADJACENT PAIR FREQUENCIES (MAX-HEAP)")

    def _active_session(self) -> Any:
        return self.visual_session if self.mode == "visual" else self.session

    def _toggle_play(self) -> None:
        sess = self._active_session()
        if sess is None:
            return
        if self.playing:
            self._stop_play()
        else:
            if sess.finished:
                return
            self.playing = True
            self.play_btn.configure(text="Pause")
            self.play_btn.set_active(True)
            self._schedule_tick()

    def _stop_play(self) -> None:
        self.playing = False
        self._cancel_tick()
        self.play_btn.configure(text="Play")
        self.play_btn.set_active(False)

    def _cancel_tick(self) -> None:
        if self.tick_after_id is not None:
            self.root.after_cancel(self.tick_after_id)
            self.tick_after_id = None

    def _schedule_tick(self) -> None:
        if not self.playing:
            return
        _, _, delay = SPEED_PRESETS[self.speed_idx]
        self.tick_after_id = self.root.after(delay, self._tick)

    def _tick(self) -> None:
        if not self.playing:
            return
        if self.mode == "visual":
            vs = self.visual_session
            _, count_per_tick, delay_ms = SPEED_PRESETS[self.speed_idx]
            steps_to_run = 8 if count_per_tick == -1 else count_per_tick
            t0 = time.perf_counter()
            for _ in range(steps_to_run):
                if vs.finished:
                    break
                vs.step_micro()
                # Pause briefly on key visual phases at low/medium speeds so user sees green highlights!
                if count_per_tick <= 4 and vs.phase in ("select", "mint", "apply"):
                    break
            dt = max(1e-4, delay_ms / 1000.0)
            self.measured_rate = steps_to_run / dt
            self._render_all()
            if vs.finished:
                self._stop_play()
            else:
                self._schedule_tick()
            return

        if self.session is None:
            return
        _, merges_per_tick, _ = SPEED_PRESETS[self.speed_idx]
        t0 = time.perf_counter()
        if merges_per_tick == -1:
            # Time-budgeted burst so MAX runs smoothly at ~30 FPS without freezing UI.
            done = 0
            while not self.session.finished and (time.perf_counter() - t0) < 0.028:
                ev = self.session.step_one()
                if ev is None:
                    break
                self.last_event = ev
                done += 1
            dt = max(1e-4, time.perf_counter() - t0)
            self.measured_rate = done / dt
        else:
            evs = self.session.step_many(merges_per_tick)
            if evs:
                self.last_event = evs[-1]
            dt = max(1e-4, (SPEED_PRESETS[self.speed_idx][2]) / 1000.0)
            self.measured_rate = len(evs) / dt

        self._render_all()
        if self.session.finished:
            self._stop_play()
        else:
            self._schedule_tick()

    def _step_one(self) -> None:
        self._stop_play()
        if self.mode == "visual":
            self.visual_session.step_micro()
            self._render_all()
            return
        if self.session is None:
            return
        ev = self.session.step_one()
        if ev is not None:
            self.last_event = ev
        self._render_all()

    def _step_full_round(self) -> None:
        if self.mode != "visual":
            return
        self._stop_play()
        self.visual_session.step_round()
        self._render_all()

    def _reset_session(self) -> None:
        self._stop_play()
        if self.mode == "visual":
            self.visual_session.reset()
            self.selected_chip_id = None
            self._render_all()
            return
        if self.session is None:
            return
        self.session.reset()
        self.last_event = None
        self.measured_rate = 0.0
        self.selected_chip_id = None
        self._render_all()

    def _set_sample(self, name: str) -> None:
        self.probe_box.delete("1.0", "end")
        self.probe_box.insert("1.0", SAMPLES[name])
        self._render_live_tokenization()

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render_all(self) -> None:
        sess = self._active_session()
        if sess is None:
            return
        rate_str = f"  |  {self.measured_rate:,.0f} steps/s" if self.playing else "  |  PAUSED"
        if self.mode == "visual":
            vs = self.visual_session
            self.corpus_lbl.configure(
                text=(
                    f"VISUAL COUNT CORPUS  |  {len(vs.corpus_lines)} lines · {len(vs.chunks)} chunks  |  "
                    f"PHASE: {vs.phase.upper()} ({vs.scan_chunk_idx}/{len(vs.chunks)} scanned)"
                )
            )
            self.status_lbl.configure(
                text=f"VOCAB {vs.vocab_size} / {vs.target_vocab_size}  |  MERGES {vs.num_merges}{rate_str}"
            )
        else:
            s = self.session
            assert s is not None
            mb = s.total_bytes / 1_000_000
            self.corpus_lbl.configure(
                text=(
                    f"CORPUS: {s.corpus_label}  |  {mb:.1f} MB ({s.total_bytes:,} bytes)  |  "
                    f"{s.total_chunks:,} chunks -> {len(s.chunk_counts):,} unique  |  init {s.init_seconds:.2f}s"
                )
            )
            self.status_lbl.configure(
                text=f"VOCAB {s.vocab_size:,} / {s.target_vocab_size:,}  |  MERGES {s.num_merges:,}{rate_str}"
            )
        self.vocab_count_lbl.configure(text=f"{sess.vocab_size:,} tokens ({sess.num_merges:,} merged)")
        self._render_progress()
        if self.mode == "visual":
            self._render_visual_corpus()
        self._render_pairs()
        self._render_vocab()
        self._render_live_tokenization()

    def _render_progress(self) -> None:
        c = self.progress_canvas
        c.delete("all")
        sess = self._active_session()
        if sess is None:
            return
        w = c.winfo_width()
        h = c.winfo_height()
        denom = max(1, sess.target_vocab_size - 256)
        frac = min(1.0, sess.num_merges / denom)
        c.create_rectangle(0, 0, int(w * frac), h, fill=C_GREEN if self.mode == "visual" and self.visual_session.phase in ("select", "mint", "apply") else C_TEAL, outline="")

    def _render_visual_corpus(self) -> None:
        c = self.corpus_vis_canvas
        c.delete("all")
        if self.mode != "visual":
            return
        vs = self.visual_session
        phase_labels = {
            "scan": f"SCANNING {vs.scan_chunk_idx}/{len(vs.chunks)}",
            "select": "MAX FOUND!",
            "mint": "ADDED TO VOCAB!",
            "apply": "RE-TOKENIZED!",
        }
        self.corpus_phase_lbl.configure(
            text=phase_labels.get(vs.phase, vs.phase.upper()),
            fg=C_GREEN if vs.phase in ("select", "mint", "apply") else C_CYAN,
        )

        w = max(320, c.winfo_width())
        x = 8
        y = 8
        cur_line = 0
        newest_id = vs.minted_event.new_id if vs.minted_event is not None else -1

        for ch in vs.corpus_chunks_view():
            if ch.line_index != cur_line:
                cur_line = ch.line_index
                x = 8
                y += 30
            if y > max(220, c.winfo_height()) - 24:
                break

            # Draw subtle chunk group bracket & token pills
            for t in ch.tokens:
                lbl = "␠" if t.repr == "' '" else t.repr.strip("'")
                if len(lbl) > 14:
                    lbl = lbl[:13] + "…"
                pw = max(18, len(lbl) * 7 + 8)
                if x + pw > w - 16:
                    x = 8
                    y += 25
                is_new = ch.is_touched and t.id == newest_id
                if is_new:
                    fill, bd, fg = C_GREEN_BG, C_GREEN, "#ffffff"
                elif ch.is_scanning:
                    fill, bd, fg = C_CYAN_BG, C_CYAN, "#ffffff"
                elif not t.is_base:
                    fill, bd, fg = C_TEAL_BG, C_TEAL_BORDER, "#eefaf8"
                else:
                    fill, bd, fg = "#0f1a24", C_BORDER, C_TEXT
                c.create_rectangle(x, y, x + pw, y + 21, fill=fill, outline=bd)
                c.create_text(x + pw / 2, y + 10, text=lbl, fill=fg, font=("Consolas", 8))
                x += pw + 2
            x += 5  # tiny visual gap between pre-tokenized chunks

    def _render_pairs(self) -> None:
        c = self.pairs_canvas
        c.delete("all")
        sess = self._active_session()
        if sess is None:
            return

        if self.mode == "visual":
            vs = self.visual_session
            stats = vs.top_pair_stats(limit=14)
            if vs.phase == "scan":
                self.winner_banner.configure(
                    bg=C_CYAN_BG, highlightbackground=C_CYAN,
                    text=f"SCANNING CORPUS ({vs.scan_chunk_idx}/{len(vs.chunks)} chunks) — counting adjacent tokens..."
                )
            elif vs.phase == "select" and vs.winner_pair is not None:
                a, b = vs.winner_pair
                la = repr(vs.id_to_token[a].decode("utf-8", errors="replace"))
                rb = repr(vs.id_to_token[b].decode("utf-8", errors="replace"))
                self.winner_banner.configure(
                    bg=C_GREEN_BG, highlightbackground=C_GREEN,
                    text=f"WINNER SELECTED (MAX): {la}+{rb} (count={vs.winner_freq})"
                )
            elif vs.phase == "mint" and vs.minted_event is not None:
                ev = vs.minted_event
                self.winner_banner.configure(
                    bg=C_GREEN_BG, highlightbackground=C_GREEN,
                    text=f"ADDED TO VOCAB #{ev.new_id}: {ev.left_repr}+{ev.right_repr} -> {ev.merged_repr}"
                )
            elif vs.phase == "apply" and vs.minted_event is not None:
                ev = vs.minted_event
                self.winner_banner.configure(
                    bg=C_TEAL_BG, highlightbackground=C_TEAL,
                    text=f"CORPUS RE-TOKENIZED with #{ev.new_id} {ev.merged_repr} ({len(vs.touched_chunks)} chunks)"
                )
            deltas = vs.last_deltas
            highlight_green = vs.phase in ("select", "mint")
        else:
            assert self.session is not None
            stats = self.session.top_pair_stats(limit=22)
            next_w = self.session.peek_next_winner()
            deltas = {}
            highlight_green = False
            self.winner_banner.configure(bg=C_TEAL_BG, highlightbackground=C_TEAL_BORDER)
            if self.last_event is not None:
                ev = self.last_event
                self.winner_banner.configure(
                    text=f"MINTED #{ev.new_id}: {ev.left_repr}+{ev.right_repr} -> {ev.merged_repr}  (freq {ev.frequency:,})"
                )
            elif next_w is not None:
                (a, b), cnt = next_w
                la = repr(self.session.id_to_token[a].decode("utf-8", errors="replace"))
                rb = repr(self.session.id_to_token[b].decode("utf-8", errors="replace"))
                self.winner_banner.configure(
                    text=f"READY AT 256 BASE BYTES  |  HIGHEST NEXT: ({la} + {rb}) freq={cnt:,}"
                )

        if not stats:
            c.create_text(20, 30, anchor="w", text="Scanning first chunk...", fill=C_DIM, font=self.mono_sm)
            return

        w = max(320, c.winfo_width())
        max_cnt = max(1, stats[0].count)
        y = 6
        row_h = 26 if self.mode == "visual" else 28

        c.create_text(8, y + 6, anchor="w", text="RK  PAIR              COUNT    SHARE", fill=C_DIM, font=("Consolas", 8, "bold"))
        y += 18

        for st in stats:
            if y + row_h > max(160, c.winfo_height()):
                break
            is_top = st.is_next_winner
            delta = deltas.get((st.left_id, st.right_id), 0)
            if is_top and highlight_green:
                bg, bd, bar_col = C_GREEN_BG, C_GREEN, C_GREEN
            elif is_top:
                bg, bd, bar_col = C_TEAL_BG, C_TEAL, C_TEAL
            elif delta > 0:
                bg, bd, bar_col = C_CYAN_BG, C_CYAN, C_CYAN
            else:
                bg, bd, bar_col = "#0c1620", C_BORDER, C_TEAL_BORDER

            c.create_rectangle(4, y, w - 4, y + row_h - 3, fill=bg, outline=bd)

            pair_txt = f"{st.left_repr}+{st.right_repr}"
            if len(pair_txt) > 13:
                pair_txt = pair_txt[:12] + "…"
            d_txt = f"+{delta}" if delta > 0 else ""
            line = f"{st.rank:>2}  {pair_txt:<14} {st.count:>7,} {d_txt:<3} {st.share_pct:>4.1f}%"
            c.create_text(
                10, y + 11, anchor="w", text=line,
                fill="#ffffff" if (is_top or delta > 0) else C_TEXT, font=self.mono_sm
            )

            bar_x0 = max(270, int(w * 0.78))
            bar_max = max(24, w - bar_x0 - 10)
            bar_w = max(4, int(bar_max * (st.count / max_cnt)))
            c.create_rectangle(bar_x0, y + 6, bar_x0 + bar_w, y + row_h - 9, fill=bar_col, outline="")
            y += row_h

    def _render_vocab(self) -> None:
        sess = self._active_session()
        if sess is None:
            return
        q = self.vocab_search.get()
        items = sess.search_vocab(q, limit=50)

        t = self.vocab_text
        t.configure(state="normal")
        t.delete("1.0", "end")
        t.insert("end", f"{'ID':>6}  {'TOKEN':<16} {'RULE':<20} {'FREQ':>9}\n", "head")
        t.insert("end", "-" * 56 + "\n", "head")
        if not items:
            t.insert("end", "  (0 learned merges yet — base bytes 0..255 active)\n", "dim")
        for idx, ev in enumerate(items):
            rule = f"{ev.left_repr}+{ev.right_repr}"
            if len(rule) > 19:
                rule = rule[:18] + "…"
            tok = ev.merged_repr
            if len(tok) > 15:
                tok = tok[:14] + "…"
            row_str = f"#{ev.new_id:<5} {tok:<16} {rule:<20} {ev.frequency:>9,}\n"
            if idx == 0 and not q.strip():
                t.insert("end", row_str, "newest")
            else:
                t.insert("end", row_str, "dim")
        t.configure(state="disabled")

    def _render_live_tokenization(self) -> None:
        c = self.tokens_canvas
        c.delete("all")
        sess = self._active_session()
        if sess is None:
            return

        txt = self.probe_box.get("1.0", "end-1c")
        res = sess.tokenize_live(txt)
        self.tok_metrics_lbl.configure(
            text=(
                f"Tokens: {res.num_tokens} | Bytes: {res.num_bytes} | "
                f"{res.bytes_per_token:.2f} B/tok | "
                f"Fallback: {res.byte_fallback_rate * 100:.1f}% | "
                f"{'Exact' if res.round_trip_exact else 'Diff'}"
            )
        )

        w = max(320, c.winfo_width())
        x = 12
        y = 12
        for idx, tok in enumerate(res.tokens[:120]):
            bw = max(42, len(tok.repr) * 8 + 14)
            if x + bw > w - 12:
                x = 12
                y += 48
            is_sel = tok.id == self.selected_chip_id
            fill = C_TEAL_BG if not tok.is_base else C_PANEL
            bd = "#ffffff" if is_sel else (C_TEAL if not tok.is_base else C_BORDER)
            tag = f"chip_{idx}"
            c.create_rectangle(x, y, x + bw, y + 40, fill=fill, outline=bd, tags=tag)
            c.create_text(
                x + bw / 2, y + 14, text=tok.repr,
                fill="#ffffff" if not tok.is_base else C_TEXT, font=self.mono_sm, tags=tag
            )
            c.create_text(x + bw / 2, y + 30, text=f"#{tok.id}", fill=C_DIM, font=("Consolas", 8), tags=tag)
            c.tag_bind(tag, "<Button-1>", lambda _e, tid=tok.id: self._inspect_chip(tid))
            x += bw + 6

    def _inspect_chip(self, tid: int) -> None:
        self.selected_chip_id = tid
        sess = self._active_session()
        assert sess is not None
        raw = sess.id_to_token[tid]
        hx = raw.hex(" ").upper()
        if tid < 256:
            self.chip_detail_lbl.configure(
                text=f"Selected #{tid} {raw!r} — Raw UTF-8 base byte [0x{hx}]"
            )
        else:
            ev = sess.history[tid - 256]
            self.chip_detail_lbl.configure(
                text=(
                    f"Selected #{tid} {ev.merged_repr} — merged from "
                    f"(#{ev.left_id}:{ev.left_repr} + #{ev.right_id}:{ev.right_repr}) "
                    f"at step {ev.step} (freq {ev.frequency:,})"
                )
            )
        self._render_live_tokenization()


def main() -> None:
    root = tk.Tk()
    LiveTrainerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
