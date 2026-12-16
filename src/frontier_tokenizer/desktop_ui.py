"""
Native desktop visual simulator for Frontier Tokenizer ("Frontier Tokenizer Lab").

Two built-in modes:
- **Tiny Trace (Exact Math)**: Classic 3-word corpus (``low`` x5, ``lower`` x2,
  ``newest`` x6) showing 100% of every pair count, heap pop, and pointer update.
- **Realistic (WikiText-2 · 10.8 MB)**: Standard NLP benchmark corpus trained to
  16,384 tokens for authentic OpenAI-style subword tokenization.

Launch with:
    uv run frontier-tokenizer-lab
"""

from __future__ import annotations

import ctypes
import sys
import tkinter as tk
from tkinter import filedialog
from typing import Any

from frontier_tokenizer.corpus import (
    download_standard_corpus,
    get_standard_or_fallback_corpus,
    get_tiny_corpus,
    summarize_corpus,
)
from frontier_tokenizer.levels import QUEST_LEVELS, LevelRunResult, QuestLevel, run_level_code
from frontier_tokenizer.simulator import simulate_pipeline
from frontier_tokenizer.utf8_levels import UTF8_QUEST_LEVELS

# Flux-inspired dark slate & teal palette
C_BG = "#081018"
C_PANEL = "#0c1722"
C_CTRL = "#122331"
C_CTRL_HOVER = "#193042"
C_BORDER = "#1a2d3d"
C_TEAL_BG = "#144740"
C_TEAL_BORDER = "#246e64"
C_TEAL = "#38d9c0"
C_TEXT = "#d8e6f0"
C_MUTED = "#7b97ad"
C_DIM = "#4a657a"
C_AMBER = "#eab308"
C_AMBER_BG = "#33280c"

STAGE_ORDER: list[tuple[str, str, str]] = [
    ("corpus_in", "01. Input Corpus", "#94a3b8"),
    ("bytes", "02. UTF-8 Bytes", "#38bdf8"),
    ("pretokenize", "03. Pre-Tokenize", "#60a5fa"),
    ("word_table", "04. Word Table", "#818cf8"),
    ("pop_heap", "05. Pop Max-Heap", "#34d399"),
    ("mint_token", "06. Mint Token", "#2dd4bf"),
    ("update_linked", "07. Update Linked", "#22d3ee"),
    ("freeze_vocab", "08. Freeze Vocab", "#10b981"),
    ("heap_encode", "09. Heap Encode", "#a78bfa"),
    ("special_guard", "10. Special Guard", "#fbbf24"),
    ("stream_decode", "11. Stream Decode", "#f472b6"),
    ("metrics", "12. Metrics", "#4ade80"),
]


def _enable_windows_polish(root: tk.Tk) -> None:
    """Enable crisp HiDPI scaling and dark titlebar on Windows."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # noqa: BLE001
        pass
    try:
        root.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        val = ctypes.c_int(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            hwnd, 20, ctypes.byref(val), ctypes.sizeof(val)
        )
    except Exception:  # noqa: BLE001
        pass


class FlatButton(tk.Label):
    """Minimal flat 1px-bordered button matching the dark lab aesthetic."""

    def __init__(
        self,
        parent: tk.Widget,
        text: str,
        command: Any,
        *,
        active: bool = False,
        padx: int = 10,
        pady: int = 4,
        font: tuple[str, int] = ("Segoe UI", 9),
    ) -> None:
        self._active = active
        self._command = command
        self._disabled = False
        bg = C_TEAL_BG if active else C_CTRL
        bd = C_TEAL_BORDER if active else C_BORDER
        fg = "#eefaf8" if active else C_TEXT
        super().__init__(
            parent,
            text=text,
            bg=bg,
            fg=fg,
            font=font,
            padx=padx,
            pady=pady,
            highlightthickness=1,
            highlightbackground=bd,
            cursor="hand2",
        )
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Button-1>", self._on_click)

    def set_active(self, active: bool) -> None:
        self._active = active
        self._refresh_colors(hover=False)

    def set_disabled(self, disabled: bool) -> None:
        self._disabled = disabled
        self.configure(cursor="" if disabled else "hand2")
        self._refresh_colors(hover=False)

    def _refresh_colors(self, *, hover: bool) -> None:
        if self._disabled:
            self.configure(bg=C_PANEL, fg=C_DIM, highlightbackground=C_BORDER)
            return
        if self._active:
            self.configure(bg=C_TEAL_BG, fg="#eefaf8", highlightbackground=C_TEAL_BORDER)
        elif hover:
            self.configure(bg=C_CTRL_HOVER, fg="#ffffff", highlightbackground="#29465c")
        else:
            self.configure(bg=C_CTRL, fg=C_TEXT, highlightbackground=C_BORDER)

    def _on_enter(self, _evt: tk.Event) -> None:
        if not self._disabled:
            self._refresh_colors(hover=True)

    def _on_leave(self, _evt: tk.Event) -> None:
        self._refresh_colors(hover=False)

    def _on_click(self, _evt: tk.Event) -> None:
        if not self._disabled and self._command:
            self._command()


class TokenizerLabApp:
    """Interactive desktop step-by-step simulator for FrontierTokenizer."""

    def __init__(self, root: tk.Tk, *, initial_preset: str = "tiny") -> None:
        self.root = root
        self.root.title("Frontier Tokenizer Lab")
        self.root.configure(bg=C_BG)
        self.root.geometry("1440x880")
        self.root.minsize(1140, 740)
        _enable_windows_polish(self.root)

        self.mono = ("Consolas", 10)
        self.mono_sm = ("Consolas", 9)
        self.mono_lg = ("Consolas", 11, "bold")
        self.ui_font = ("Segoe UI", 9)
        self.ui_bold = ("Segoe UI", 9, "bold")

        # Two explicit modes: "tiny" (exact math) and "realistic" (WikiText-2 10.8 MB)
        self.corpus_preset: str = initial_preset
        self.corpus_docs: list[str] = []
        self.corpus_label: str = ""
        self.probe_text: str = ""
        self.pattern_name: str = "o200k"
        self.vocab_size: int = 264
        self.min_frequency: int = 1
        self.max_detailed: int = 12

        self.sim_data: dict[str, Any] = {}
        self.step_idx: int = 0
        self.playing: bool = False
        self.play_after_id: str | None = None
        self.speeds: list[tuple[str, int]] = [
            ("0.5 /s", 1800),
            ("1 /s", 1000),
            ("2 /s", 500),
            ("4 /s", 220),
        ]
        self.speed_idx: int = 1
        self.guide_enabled: bool = True
        self.center_view: str = "canvas"  # "canvas" | "corpus" | "learn"
        self.right_tab: str = "split"  # "split" | "inspector" | "code"
        self.selected_token_id: int | None = None

        # Code Quest tracks ("bpe" = Tokenizer Quest, "utf8" = UTF-8 Quest)
        self.app_mode: str = "sim"  # "sim" | "quest"
        self.quest_tracks: dict[str, dict[str, Any]] = {
            "bpe": {
                "title": "TOKENIZER QUEST (7 LEVELS)",
                "levels": QUEST_LEVELS,
                "level_idx": 0,
                "code_buffers": {lvl.number: lvl.starter_code for lvl in QUEST_LEVELS},
                "live_inputs": {lvl.number: lvl.default_live_input for lvl in QUEST_LEVELS},
                "hints_shown": {lvl.number: 0 for lvl in QUEST_LEVELS},
                "results": {},
            },
            "utf8": {
                "title": "UTF-8 QUEST (7 LEVELS)",
                "levels": UTF8_QUEST_LEVELS,
                "level_idx": 0,
                "code_buffers": {lvl.number: lvl.starter_code for lvl in UTF8_QUEST_LEVELS},
                "live_inputs": {lvl.number: lvl.default_live_input for lvl in UTF8_QUEST_LEVELS},
                "hints_shown": {lvl.number: 0 for lvl in UTF8_QUEST_LEVELS},
                "results": {},
            },
        }
        self.active_quest_track: str = "bpe"

        self._build_layout()
        self._bind_keys()
        if initial_preset in ("quest", "utf8"):
            self._apply_preset("tiny", run=True)
            self._enter_quest_mode("utf8" if initial_preset == "utf8" else "bpe")
        else:
            self._apply_preset(initial_preset, run=True)

    # ------------------------------------------------------------------
    # Layout Construction
    # ------------------------------------------------------------------

    def _build_layout(self) -> None:
        # 1. Top Bar
        top = tk.Frame(self.root, bg=C_PANEL, height=40, highlightthickness=1, highlightbackground=C_BORDER)
        top.pack(side="top", fill="x")
        top.pack_propagate(False)

        left_top = tk.Frame(top, bg=C_PANEL)
        left_top.pack(side="left", padx=12, fill="y")

        logo = tk.Canvas(left_top, width=14, height=14, bg=C_PANEL, highlightthickness=0)
        logo.create_rectangle(1, 1, 6, 6, fill=C_TEAL, outline="")
        logo.create_rectangle(8, 1, 13, 6, fill="#60a5fa", outline="")
        logo.create_rectangle(1, 8, 6, 13, fill="#818cf8", outline="")
        logo.create_rectangle(8, 8, 13, 13, fill=C_TEAL_BG, outline=C_TEAL)
        logo.pack(side="left", pady=12)

        tk.Label(
            left_top, text="Frontier", bg=C_PANEL, fg="#f1f5f9", font=("Segoe UI", 11, "bold")
        ).pack(side="left", padx=(7, 12))

        # Two primary dataset modes
        self.preset_btns: dict[str, FlatButton] = {}
        self.preset_btns["tiny"] = FlatButton(
            left_top, "Tiny Trace (Exact Math)", lambda: self._apply_preset("tiny", run=True), active=True
        )
        self.preset_btns["tiny"].pack(side="left", padx=2, pady=6)
        self.preset_btns["realistic"] = FlatButton(
            left_top, "Realistic (WikiText-2)", lambda: self._apply_preset("realistic", run=True)
        )
        self.preset_btns["realistic"].pack(side="left", padx=2, pady=6)
        self.preset_btns["quest"] = FlatButton(
            left_top, "Tokenizer Quest", lambda: self._enter_quest_mode("bpe")
        )
        self.preset_btns["quest"].pack(side="left", padx=2, pady=6)
        self.preset_btns["utf8"] = FlatButton(
            left_top, "UTF-8 Quest", lambda: self._enter_quest_mode("utf8")
        )
        self.preset_btns["utf8"].pack(side="left", padx=2, pady=6)

        tk.Frame(left_top, bg=C_BORDER, width=1).pack(side="left", fill="y", padx=8, pady=8)

        # Phase jumps
        self.mode_btns: dict[str, FlatButton] = {}
        for mode_id, label in [("train", "1 Train"), ("encode", "2 Encode"), ("stream", "3 Stream")]:
            btn = FlatButton(left_top, label, lambda m=mode_id: self._jump_to_mode(m))
            btn.pack(side="left", padx=2, pady=6)
            self.mode_btns[mode_id] = btn

        tk.Frame(left_top, bg=C_BORDER, width=1).pack(side="left", fill="y", padx=8, pady=8)

        self.corpus_btn = FlatButton(left_top, "Corpus", lambda: self._toggle_center_view("corpus"))
        self.corpus_btn.pack(side="left", padx=2, pady=6)
        self.learn_btn = FlatButton(left_top, "Learn", lambda: self._toggle_center_view("learn"))
        self.learn_btn.pack(side="left", padx=2, pady=6)

        right_top = tk.Frame(top, bg=C_PANEL)
        right_top.pack(side="right", padx=14, fill="y")
        self.telemetry_lbl = tk.Label(right_top, text="", bg=C_PANEL, fg=C_MUTED, font=self.mono_sm)
        self.telemetry_lbl.pack(side="right", pady=10)

        # Shell containers below top bar: Simulator vs Code Quest
        self.sim_shell = tk.Frame(self.root, bg=C_BG)
        self.sim_shell.pack(side="top", fill="both", expand=True)

        self.quest_shell = tk.Frame(self.root, bg=C_BG)
        self._build_quest_shell()

        # 2. Control-Flow Breadcrumb Strip (makes control flow unmistakable)
        cf_bar = tk.Frame(self.sim_shell, bg="#0a131c", height=26, highlightthickness=1, highlightbackground=C_BORDER)
        cf_bar.pack(side="top", fill="x")
        cf_bar.pack_propagate(False)
        self.cf_lbl = tk.Label(
            cf_bar, text="", bg="#0a131c", fg=C_TEAL, font=("Consolas", 9), anchor="w", padx=14
        )
        self.cf_lbl.pack(fill="both", expand=True)

        # 3. Main Workspace (Left Rail + Center Canvas + Right Walkthrough/Inspector)
        mid = tk.Frame(self.sim_shell, bg=C_BG)
        mid.pack(side="top", fill="both", expand=True)

        self.left_rail = tk.Frame(mid, bg=C_PANEL, width=176, highlightthickness=1, highlightbackground=C_BORDER)
        self.left_rail.pack(side="left", fill="y")
        self.left_rail.pack_propagate(False)

        tk.Label(
            self.left_rail, text="EXECUTION FLOW", bg=C_PANEL, fg=C_DIM, font=("Consolas", 8, "bold"), anchor="w"
        ).pack(fill="x", padx=12, pady=(10, 6))

        self.stage_rows: dict[str, tuple[tk.Frame, tk.Label]] = {}
        for st_id, st_label, dot_color in STAGE_ORDER:
            row = tk.Frame(self.left_rail, bg=C_PANEL, cursor="hand2")
            row.pack(fill="x", padx=4, pady=1)
            dot = tk.Canvas(row, width=8, height=8, bg=C_PANEL, highlightthickness=0)
            dot.create_rectangle(1, 1, 7, 7, fill=dot_color, outline="")
            dot.pack(side="left", padx=(8, 7), pady=6)
            lbl = tk.Label(row, text=st_label, bg=C_PANEL, fg=C_MUTED, font=self.ui_font, anchor="w")
            lbl.pack(side="left", fill="x", expand=True, pady=3)
            for w in (row, dot, lbl):
                w.bind("<Button-1>", lambda _e, s=st_id: self._jump_to_stage(s))
            self.stage_rows[st_id] = (row, lbl)

        self.right_pane = tk.Frame(mid, bg=C_PANEL, width=420, highlightthickness=1, highlightbackground=C_BORDER)
        self.right_pane.pack(side="right", fill="y")
        self.right_pane.pack_propagate(False)
        self._build_right_pane()

        self.center_host = tk.Frame(mid, bg=C_BG)
        self.center_host.pack(side="left", fill="both", expand=True)

        self.canvas = tk.Canvas(self.center_host, bg=C_BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _e: self._render_canvas())

        self.corpus_frame = tk.Frame(self.center_host, bg=C_BG)
        self._build_corpus_view()

        self.learn_frame = tk.Frame(self.center_host, bg=C_BG)
        self._build_learn_view()

        # 4. Bottom Docked Calculation + Transport Bar
        self._build_bottom_dock()

    def _build_right_pane(self) -> None:
        tab_bar = tk.Frame(self.right_pane, bg=C_PANEL)
        tab_bar.pack(fill="x", padx=10, pady=(8, 6))

        self.tab_btns: dict[str, FlatButton] = {}
        for key, label in [("split", "Code + Guide"), ("inspector", "Token Tree"), ("code", "Code [V]")]:
            b = FlatButton(tab_bar, label, lambda k=key: self._set_right_tab(k), padx=8, pady=3)
            b.pack(side="left", padx=(0, 4))
            self.tab_btns[key] = b

        FlatButton(tab_bar, "Trace [R]", self._trace_selected_token, padx=8, pady=3).pack(side="right")

        self.code_box = tk.Frame(self.right_pane, bg=C_BG, highlightthickness=1, highlightbackground=C_BORDER)
        self.code_header = tk.Label(
            self.code_box, text="", bg=C_PANEL, fg=C_TEAL, font=self.mono_sm, anchor="w", padx=8, pady=4
        )
        self.code_header.pack(fill="x")
        self.code_text = tk.Text(
            self.code_box,
            bg=C_BG,
            fg=C_MUTED,
            font=("Consolas", 9),
            height=13,
            relief="flat",
            wrap="none",
            padx=6,
            pady=6,
            state="disabled",
            cursor="arrow",
        )
        self.code_text.tag_configure("active_line", background=C_TEAL_BG, foreground="#f8fafc")
        self.code_text.tag_configure("lineno", foreground=C_DIM)
        self.code_text.pack(fill="both", expand=True)

        self.insp_box = tk.Frame(self.right_pane, bg=C_PANEL)
        self.insp_text = tk.Text(
            self.insp_box,
            bg=C_PANEL,
            fg=C_TEXT,
            font=("Consolas", 9),
            relief="flat",
            wrap="word",
            padx=10,
            pady=6,
            state="disabled",
            cursor="arrow",
        )
        self.insp_text.tag_configure("section", foreground=C_DIM, font=("Consolas", 8, "bold"))
        self.insp_text.tag_configure("key", foreground=C_MUTED)
        self.insp_text.tag_configure("val", foreground=C_TEAL)
        self.insp_text.tag_configure("prose", foreground="#d8e6f0", font=("Segoe UI", 9))
        self.insp_text.tag_configure("next", foreground=C_AMBER, font=("Segoe UI", 9))
        self.insp_text.pack(fill="both", expand=True)

        self._apply_right_tab_layout()

    def _build_corpus_view(self) -> None:
        top_c = tk.Frame(self.corpus_frame, bg=C_BG)
        top_c.pack(fill="x", padx=18, pady=(14, 8))

        tk.Label(
            top_c, text="TRAINING CORPUS & STANDARD DATASETS", bg=C_BG, fg="#f1f5f9", font=("Consolas", 10, "bold")
        ).pack(side="left")

        btn_row = tk.Frame(top_c, bg=C_BG)
        btn_row.pack(side="right")
        FlatButton(btn_row, "Download WikiText-2 (10.8MB)", lambda: self._download_standard("wikitext2")).pack(side="left", padx=3)
        FlatButton(btn_row, "Download Shakespeare (1.1MB)", lambda: self._download_standard("shakespeare")).pack(side="left", padx=3)
        FlatButton(btn_row, "Load File...", self._load_corpus_file).pack(side="left", padx=3)
        FlatButton(btn_row, "Apply & Simulate", self._apply_corpus_edits, active=True).pack(side="left", padx=(4, 0))

        cfg = tk.Frame(self.corpus_frame, bg=C_PANEL, highlightthickness=1, highlightbackground=C_BORDER)
        cfg.pack(fill="x", padx=18, pady=(0, 10))

        tk.Label(cfg, text="PROBE:", bg=C_PANEL, fg=C_DIM, font=self.mono_sm).grid(row=0, column=0, padx=(10, 6), pady=8, sticky="w")
        self.probe_entry = tk.Entry(
            cfg, bg=C_BG, fg=C_TEXT, insertbackground=C_TEAL, font=self.mono_sm, relief="flat",
            highlightthickness=1, highlightbackground=C_BORDER, width=42
        )
        self.probe_entry.grid(row=0, column=1, padx=4, pady=8, sticky="ew")

        tk.Label(cfg, text="PATTERN:", bg=C_PANEL, fg=C_DIM, font=self.mono_sm).grid(row=0, column=2, padx=(12, 6), pady=8)
        self.pattern_var = tk.StringVar(value=self.pattern_name)
        pat_menu = tk.OptionMenu(cfg, self.pattern_var, "o200k", "cl100k", "gpt2")
        pat_menu.configure(
            bg=C_CTRL, fg=C_TEXT, activebackground=C_CTRL_HOVER, activeforeground="#fff",
            highlightthickness=1, highlightbackground=C_BORDER, relief="flat", font=self.mono_sm
        )
        pat_menu["menu"].configure(bg=C_PANEL, fg=C_TEXT, font=self.mono_sm)
        pat_menu.grid(row=0, column=3, padx=4, pady=8)

        tk.Label(cfg, text="VOCAB:", bg=C_PANEL, fg=C_DIM, font=self.mono_sm).grid(row=0, column=4, padx=(12, 6), pady=8)
        self.vocab_entry = tk.Entry(
            cfg, bg=C_BG, fg=C_TEAL, insertbackground=C_TEAL, font=self.mono_sm, relief="flat",
            highlightthickness=1, highlightbackground=C_BORDER, width=8
        )
        self.vocab_entry.grid(row=0, column=5, padx=(4, 12), pady=8)
        cfg.columnconfigure(1, weight=1)

        self.corpus_summary_lbl = tk.Label(
            self.corpus_frame, text="", bg=C_BG, fg=C_TEAL, font=self.mono_sm, anchor="w"
        )
        self.corpus_summary_lbl.pack(fill="x", padx=18, pady=(0, 6))

        split_c = tk.Frame(self.corpus_frame, bg=C_BG)
        split_c.pack(fill="both", expand=True, padx=18, pady=(0, 14))

        left_box = tk.Frame(split_c, bg=C_PANEL, highlightthickness=1, highlightbackground=C_BORDER)
        left_box.pack(side="left", fill="both", expand=True, padx=(0, 8))
        tk.Label(
            left_box, text="CORPUS PREVIEW / EDITOR (first 120 lines shown; editable for custom corpora)", bg=C_PANEL, fg=C_DIM, font=("Consolas", 8, "bold"), anchor="w"
        ).pack(fill="x", padx=10, pady=6)
        self.corpus_editor = tk.Text(
            left_box, bg=C_BG, fg=C_TEXT, insertbackground=C_TEAL, font=self.mono_sm, relief="flat", wrap="word", padx=10, pady=8
        )
        self.corpus_editor.pack(fill="both", expand=True)

        right_box = tk.Frame(split_c, bg=C_PANEL, width=360, highlightthickness=1, highlightbackground=C_BORDER)
        right_box.pack(side="right", fill="y")
        right_box.pack_propagate(False)
        tk.Label(
            right_box, text="TOP CORPUS CHUNKS DRIVING BPE", bg=C_PANEL, fg=C_DIM, font=("Consolas", 8, "bold"), anchor="w"
        ).pack(fill="x", padx=10, pady=6)
        self.corpus_chunks_text = tk.Text(
            right_box, bg=C_BG, fg=C_MUTED, font=self.mono_sm, relief="flat", wrap="none", padx=10, pady=8, state="disabled"
        )
        self.corpus_chunks_text.pack(fill="both", expand=True)

    def _build_learn_view(self) -> None:
        box = tk.Frame(self.learn_frame, bg=C_BG)
        box.pack(fill="both", expand=True, padx=28, pady=24)

        tk.Label(
            box, text="TWO MODES & FULL CONTROL FLOW", bg=C_BG, fg=C_TEAL, font=("Consolas", 12, "bold"), anchor="w"
        ).pack(fill="x", pady=(0, 12))

        notes = (
            "MODE 1: TINY TRACE (EXACT MATH)\n"
            "  Uses 3 classic words: 'low' (x5), 'lower' (x2), 'newest' (x6).\n"
            "  Every single pair count, tie-break, heap pop, linked-list pointer update, and\n"
            "  neighbor count delta is visible step-by-step so you can verify the math by hand.\n\n"
            "MODE 2: REALISTIC (WIKITEXT-2 ~10.8 MB)\n"
            "  Trains 16,384 OpenAI-style tokens on real Wikipedia + code/Unicode text in ~2.8s.\n"
            "  Shows real-world subword splits ('im'+'ple'+'ment'+'ation', '123'+'45', split emojis).\n\n"
            "LINEAR PROGRAM CONTROL FLOW (01 -> 12)\n"
            "  01 Input Corpus -> 02 UTF-8 Bytes (0..255) -> 03 Regex Walls -> 04 Deduplicate & Heapify\n"
            "  -> [LOOP: 05 Pop Max-Heap -> 06 Mint ID -> 07 Rewire Linked Lists] -> 08 Freeze Vocab\n"
            "  -> 09 Min-Heap Encode -> 10 Special-Token Guard -> 11 Streaming UTF-8 Decode -> 12 Metrics\n\n"
            "SHORTCUTS:   Space = Play/Pause   |   Left/Right = Step   |   V = Code tab   |   R = Trace token"
        )
        tk.Label(
            box, text=notes, bg=C_BG, fg=C_TEXT, font=("Consolas", 10), justify="left", anchor="nw"
        ).pack(fill="both", expand=True)

    def _build_bottom_dock(self) -> None:
        dock = tk.Frame(self.sim_shell, bg=C_PANEL, highlightthickness=1, highlightbackground=C_BORDER)
        dock.pack(side="bottom", fill="x")

        self.guide_row = tk.Frame(dock, bg="#0a151f")
        self.guide_row.pack(fill="x")
        self.guide_lbl = tk.Label(
            self.guide_row, text="", bg="#0a151f", fg="#b8d4e3", font=self.ui_font, anchor="w", padx=14, pady=5
        )
        self.guide_lbl.pack(fill="x")

        calc_frame = tk.Frame(dock, bg=C_PANEL, padx=14, pady=6)
        calc_frame.pack(fill="x")

        op_top = tk.Frame(calc_frame, bg=C_PANEL)
        op_top.pack(fill="x")
        self.op_badge = tk.Label(
            op_top, text="OP", bg=C_TEAL_BG, fg="#eefaf8", font=("Consolas", 8, "bold"), padx=7, pady=1
        )
        self.op_badge.pack(side="left")
        self.op_expr = tk.Label(
            op_top, text="", bg=C_PANEL, fg=C_TEXT, font=self.mono, anchor="w", padx=10
        )
        self.op_expr.pack(side="left", fill="x", expand=True)

        self.op_table_canvas = tk.Canvas(calc_frame, bg=C_PANEL, height=62, highlightthickness=0)
        self.op_table_canvas.pack(fill="x", pady=(6, 0))
        self.op_table_canvas.bind("<Configure>", lambda _e: self._render_op_table())

        ctrl = tk.Frame(dock, bg="#0a131c", padx=12, pady=6)
        ctrl.pack(fill="x")

        self.play_btn = FlatButton(ctrl, "Play", self._toggle_play, active=False)
        self.play_btn.pack(side="left", padx=(0, 4))
        self.prev_btn = FlatButton(ctrl, "<", self._step_prev)
        self.prev_btn.pack(side="left", padx=2)
        self.next_btn = FlatButton(ctrl, ">", self._step_next)
        self.next_btn.pack(side="left", padx=2)
        self.step_btn = FlatButton(ctrl, "One step", self._step_next)
        self.step_btn.pack(side="left", padx=(4, 4))
        self.speed_btn = FlatButton(ctrl, self.speeds[self.speed_idx][0], self._cycle_speed)
        self.speed_btn.pack(side="left", padx=2)
        self.guide_btn = FlatButton(ctrl, "Guide", self._toggle_guide, active=True)
        self.guide_btn.pack(side="left", padx=(8, 2))

        self.step_counter_lbl = tk.Label(
            ctrl, text="0 / 0 steps", bg="#0a131c", fg=C_MUTED, font=self.mono_sm
        )
        self.step_counter_lbl.pack(side="right", padx=(10, 4))
        FlatButton(ctrl, "Reset", self._reset_steps).pack(side="right", padx=2)
        FlatButton(ctrl, "Jump to end", self._jump_end).pack(side="right", padx=2)

        self.progress_canvas = tk.Canvas(dock, bg="#060c12", height=5, highlightthickness=0, cursor="hand2")
        self.progress_canvas.pack(fill="x")
        self.progress_canvas.bind("<Button-1>", self._scrub_progress)
        self.progress_canvas.bind("<Configure>", lambda _e: self._render_progress())

    # ------------------------------------------------------------------
    # Code Quest (7 Interactive Levels)
    # ------------------------------------------------------------------

    def _build_quest_shell(self) -> None:
        bar = tk.Frame(self.quest_shell, bg="#0a131c", height=26, highlightthickness=1, highlightbackground=C_BORDER)
        bar.pack(side="top", fill="x")
        bar.pack_propagate(False)
        self.quest_status_lbl = tk.Label(
            bar, text="", bg="#0a131c", fg=C_TEAL, font=("Consolas", 9), anchor="w", padx=14
        )
        self.quest_status_lbl.pack(fill="both", expand=True)

        body = tk.Frame(self.quest_shell, bg=C_BG)
        body.pack(side="top", fill="both", expand=True)

        # Left rail: 7 levels
        rail = tk.Frame(body, bg=C_PANEL, width=212, highlightthickness=1, highlightbackground=C_BORDER)
        rail.pack(side="left", fill="y")
        rail.pack_propagate(False)
        self.quest_rail_title = tk.Label(
            rail, text="CODE QUEST (7 LEVELS)", bg=C_PANEL, fg=C_DIM, font=("Consolas", 8, "bold"), anchor="w"
        )
        self.quest_rail_title.pack(fill="x", padx=12, pady=(10, 6))

        self.quest_level_rows: dict[int, tuple[tk.Frame, tk.Canvas, tk.Label]] = {}
        for idx in range(7):
            num = idx + 1
            row = tk.Frame(rail, bg=C_PANEL, cursor="hand2")
            row.pack(fill="x", padx=4, pady=2)
            dot = tk.Canvas(row, width=8, height=8, bg=C_PANEL, highlightthickness=0)
            dot.create_rectangle(1, 1, 7, 7, fill=C_DIM, outline="", tags="dot")
            dot.pack(side="left", padx=(8, 7), pady=7)
            lbl = tk.Label(row, text="", bg=C_PANEL, fg=C_MUTED, font=self.ui_font, anchor="w")
            lbl.pack(side="left", fill="x", expand=True, pady=4)
            for w in (row, dot, lbl):
                w.bind("<Button-1>", lambda _e, i=idx: self._select_quest_level(i))
            self.quest_level_rows[num] = (row, dot, lbl)

        # Right pane: Idea, Hints, Verification Results
        right = tk.Frame(body, bg=C_PANEL, width=410, highlightthickness=1, highlightbackground=C_BORDER)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        r_head = tk.Frame(right, bg=C_PANEL)
        r_head.pack(fill="x", padx=10, pady=(10, 4))
        tk.Label(
            r_head, text="BRIEF & VERIFICATION", bg=C_PANEL, fg=C_DIM, font=("Consolas", 8, "bold")
        ).pack(side="left")
        self.quest_next_btn = FlatButton(
            r_head, "Next Level ->", self._quest_next_level, padx=8, pady=3
        )
        self.quest_next_btn.pack(side="right")

        self.quest_brief_text = tk.Text(
            right, bg=C_PANEL, fg=C_TEXT, font=("Consolas", 9), relief="flat",
            wrap="word", padx=10, pady=6, state="disabled", cursor="arrow"
        )
        self.quest_brief_text.tag_configure("section", foreground=C_DIM, font=("Consolas", 8, "bold"))
        self.quest_brief_text.tag_configure("prose", foreground=C_TEXT, font=("Segoe UI", 9))
        self.quest_brief_text.tag_configure("hint", foreground=C_AMBER, font=("Segoe UI", 9))
        self.quest_brief_text.tag_configure("pass", foreground="#4ade80", font=("Consolas", 9, "bold"))
        self.quest_brief_text.tag_configure("fail", foreground=C_AMBER, font=("Consolas", 9, "bold"))
        self.quest_brief_text.tag_configure("detail", foreground=C_MUTED, font=("Consolas", 8))
        self.quest_brief_text.pack(fill="both", expand=True)

        # Center: Editor (top) + Live Sandbox (bottom)
        center = tk.Frame(body, bg=C_BG)
        center.pack(side="left", fill="both", expand=True)

        ed_bar = tk.Frame(center, bg=C_PANEL, highlightthickness=1, highlightbackground=C_BORDER)
        ed_bar.pack(fill="x", padx=12, pady=(10, 0))
        self.quest_fn_lbl = tk.Label(
            ed_bar, text="", bg=C_PANEL, fg=C_TEAL, font=self.mono_sm, padx=10, pady=6
        )
        self.quest_fn_lbl.pack(side="left")
        FlatButton(ed_bar, "Run & Test (Ctrl+Enter)", self._run_quest_level, active=True, padx=10, pady=3).pack(side="right", padx=6, pady=4)
        FlatButton(ed_bar, "Solution", self._quest_load_solution, padx=8, pady=3).pack(side="right", padx=2, pady=4)
        FlatButton(ed_bar, "Reset", self._quest_reset_stub, padx=8, pady=3).pack(side="right", padx=2, pady=4)
        FlatButton(ed_bar, "Hint", self._quest_show_hint, padx=8, pady=3).pack(side="right", padx=2, pady=4)

        ed_wrap = tk.Frame(center, bg=C_BG, highlightthickness=1, highlightbackground=C_BORDER)
        ed_wrap.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        self.quest_editor = tk.Text(
            ed_wrap,
            bg="#070e15",
            fg="#e2e8f0",
            insertbackground=C_TEAL,
            font=("Consolas", 10),
            relief="flat",
            wrap="none",
            padx=12,
            pady=10,
            undo=True,
            height=14,
        )
        self.quest_editor.pack(fill="both", expand=True)
        self.quest_editor.bind("<Tab>", self._quest_insert_spaces)
        self.quest_editor.bind("<Control-Return>", lambda _e: (self._run_quest_level(), "break")[1])

        # Bottom Live Interactive Sandbox
        sb_bar = tk.Frame(center, bg=C_PANEL, highlightthickness=1, highlightbackground=C_BORDER)
        sb_bar.pack(fill="x", padx=12)
        tk.Label(sb_bar, text="LIVE SANDBOX INPUT:", bg=C_PANEL, fg=C_DIM, font=self.mono_sm, padx=10).pack(side="left", pady=6)
        self.quest_live_entry = tk.Entry(
            sb_bar, bg=C_BG, fg=C_TEXT, insertbackground=C_TEAL, font=self.mono_sm,
            relief="flat", highlightthickness=1, highlightbackground=C_BORDER
        )
        self.quest_live_entry.pack(side="left", fill="x", expand=True, padx=6, pady=5)
        self.quest_live_entry.bind("<Return>", lambda _e: self._run_quest_level())
        FlatButton(sb_bar, "Run on Input", self._run_quest_level, padx=8, pady=3).pack(side="right", padx=6, pady=4)

        self.quest_canvas = tk.Canvas(
            center, bg=C_BG, height=225, highlightthickness=1, highlightbackground=C_BORDER
        )
        self.quest_canvas.pack(fill="x", padx=12, pady=(0, 12))
        self.quest_canvas.bind("<Configure>", lambda _e: self._render_quest_preview())

    def _quest_insert_spaces(self, _event: tk.Event) -> str:
        self.quest_editor.insert("insert", "    ")
        return "break"

    def _quest_state(self) -> dict[str, Any]:
        return self.quest_tracks[self.active_quest_track]

    def _quest_levels(self) -> tuple[QuestLevel, ...]:
        return self._quest_state()["levels"]

    def _enter_quest_mode(self, track: str = "bpe") -> None:
        self._stop_play()
        if self.app_mode == "quest" and hasattr(self, "quest_editor"):
            self._save_current_quest_buffers()
        self.app_mode = "quest"
        self.active_quest_track = track
        target_btn = "utf8" if track == "utf8" else "quest"
        for k, b in self.preset_btns.items():
            b.set_active(k == target_btn)
        self.sim_shell.pack_forget()
        self.quest_shell.pack(side="top", fill="both", expand=True)
        self._select_quest_level(self._quest_state()["level_idx"], save_prev=False)

    def _enter_sim_mode(self) -> None:
        if self.app_mode == "sim":
            return
        if hasattr(self, "quest_editor"):
            self._save_current_quest_buffers()
        self.app_mode = "sim"
        self.quest_shell.pack_forget()
        self.sim_shell.pack(side="top", fill="both", expand=True)

    def _current_quest_level(self) -> QuestLevel:
        qs = self._quest_state()
        return qs["levels"][qs["level_idx"]]

    def _save_current_quest_buffers(self) -> None:
        qs = self._quest_state()
        lvl = self._current_quest_level()
        qs["code_buffers"][lvl.number] = self.quest_editor.get("1.0", "end-1c") + "\n"
        qs["live_inputs"][lvl.number] = self.quest_live_entry.get()

    def _select_quest_level(self, idx: int, *, save_prev: bool = True) -> None:
        qs = self._quest_state()
        levels = qs["levels"]
        if save_prev and hasattr(self, "quest_editor") and self.quest_editor.get("1.0", "end-1c"):
            prev = self._current_quest_level()
            if idx != qs["level_idx"]:
                qs["code_buffers"][prev.number] = self.quest_editor.get("1.0", "end-1c") + "\n"
                qs["live_inputs"][prev.number] = self.quest_live_entry.get()

        qs["level_idx"] = max(0, min(idx, len(levels) - 1))
        lvl = self._current_quest_level()

        self.quest_fn_lbl.configure(text=f"Level {lvl.number}/{len(levels)}  ·  {lvl.fn_name}")
        self.quest_editor.delete("1.0", "end")
        self.quest_editor.insert("1.0", qs["code_buffers"][lvl.number])
        self.quest_live_entry.delete(0, "end")
        self.quest_live_entry.insert(0, qs["live_inputs"][lvl.number])
        self._render_quest_chrome()
        self._render_quest_preview()

    def _quest_show_hint(self) -> None:
        qs = self._quest_state()
        lvl = self._current_quest_level()
        cur = qs["hints_shown"].get(lvl.number, 0)
        qs["hints_shown"][lvl.number] = min(len(lvl.hints), cur + 1)
        self._render_quest_chrome()

    def _quest_reset_stub(self) -> None:
        qs = self._quest_state()
        lvl = self._current_quest_level()
        qs["code_buffers"][lvl.number] = lvl.starter_code
        self.quest_editor.delete("1.0", "end")
        self.quest_editor.insert("1.0", lvl.starter_code)
        qs["results"].pop(lvl.number, None)
        self._render_quest_chrome()
        self._render_quest_preview()

    def _quest_load_solution(self) -> None:
        qs = self._quest_state()
        lvl = self._current_quest_level()
        qs["code_buffers"][lvl.number] = lvl.solution_code
        self.quest_editor.delete("1.0", "end")
        self.quest_editor.insert("1.0", lvl.solution_code)
        self._run_quest_level()

    def _quest_next_level(self) -> None:
        qs = self._quest_state()
        if qs["level_idx"] < len(qs["levels"]) - 1:
            self._select_quest_level(qs["level_idx"] + 1)

    def _run_quest_level(self) -> None:
        qs = self._quest_state()
        lvl = self._current_quest_level()
        code = self.quest_editor.get("1.0", "end-1c") + "\n"
        live_inp = self.quest_live_entry.get()
        qs["code_buffers"][lvl.number] = code
        qs["live_inputs"][lvl.number] = live_inp
        qs["results"][lvl.number] = run_level_code(lvl, code, live_input=live_inp)
        self._render_quest_chrome()
        self._render_quest_preview()

    def _render_quest_chrome(self) -> None:
        qs = self._quest_state()
        levels = qs["levels"]
        lvl = self._current_quest_level()
        passed_count = sum(1 for r in qs["results"].values() if r.passed)
        res = qs["results"].get(lvl.number)

        self.quest_rail_title.configure(text=qs["title"])
        self.telemetry_lbl.configure(
            text=f"{qs['title'].split(' ')[0]} QUEST  |  LEVEL {lvl.number} / {len(levels)}  |  SOLVED {passed_count} / {len(levels)}"
        )
        self.quest_status_lbl.configure(
            text=f"QUEST:  {lvl.title}   —   Implement `{lvl.fn_name}` and press Ctrl+Enter to test live"
        )

        for item_lvl in levels:
            row, dot, lbl = self.quest_level_rows[item_lvl.number]
            active = item_lvl.number == lvl.number
            r = qs["results"].get(item_lvl.number)
            dot_col = "#4ade80" if (r and r.passed) else (C_AMBER if r else (C_TEAL if active else C_DIM))
            bg = "#132c35" if active else C_PANEL
            fg = "#f8fafc" if active else ("#4ade80" if (r and r.passed) else C_MUTED)
            row.configure(bg=bg)
            dot.configure(bg=bg)
            dot.itemconfigure("dot", fill=dot_col)
            lbl.configure(text=item_lvl.title, bg=bg, fg=fg, font=self.ui_bold if active else self.ui_font)

        has_next = qs["level_idx"] < len(levels) - 1
        self.quest_next_btn.set_disabled(not has_next)
        self.quest_next_btn.set_active(bool(res and res.passed and has_next))

        t = self.quest_brief_text
        t.configure(state="normal")
        t.delete("1.0", "end")
        t.insert("end", "THE IDEA\n", "section")
        t.insert("end", f"{lvl.idea}\n\n", "prose")

        hints_n = qs["hints_shown"].get(lvl.number, 0)
        if hints_n > 0:
            t.insert("end", "HINTS\n", "section")
            for h_idx in range(hints_n):
                t.insert("end", f"  {h_idx + 1}. {lvl.hints[h_idx]}\n", "hint")
            t.insert("end", "\n")

        t.insert("end", "VERIFICATION TESTS\n", "section")
        if res is None:
            t.insert("end", "  Press 'Run & Test' (Ctrl+Enter) to execute your code.\n", "detail")
        elif res.error:
            t.insert("end", "  ERROR:\n", "fail")
            t.insert("end", f"{res.error}\n", "detail")
        else:
            for c in res.cases:
                tag = "pass" if c.passed else "fail"
                mark = "PASS" if c.passed else "FAIL"
                t.insert("end", f"  [{mark}] {c.name}\n", tag)
                t.insert("end", f"         {c.detail}\n", "detail")
            if res.passed:
                t.insert("end", "\n  All checks passed! Try typing custom text in Live Sandbox below.\n", "pass")
        t.configure(state="disabled")

    def _render_quest_preview(self) -> None:
        c = self.quest_canvas
        c.delete("all")
        qs = self._quest_state()
        lvl = self._current_quest_level()
        res = qs["results"].get(lvl.number)
        w = max(560, c.winfo_width())

        if res is None:
            c.create_text(
                w / 2, 108,
                text="Click 'Run & Test' (or Ctrl+Enter) to see your code execute live here.",
                fill=C_DIM, font=self.mono_sm,
            )
            return
        if res.error:
            c.create_text(24, 34, anchor="nw", text=res.error[:260], fill=C_AMBER, font=self.mono_sm)
            return

        pv = res.live_preview
        kind = pv.get("kind")
        c.create_text(
            16, 16, anchor="w",
            text=f"LIVE OUTPUT FOR {pv.get('input', '')!r}:",
            fill=C_MUTED, font=("Consolas", 8, "bold"),
        )

        if kind == "bytes":
            x = 18
            for ch in pv["chars"][:12]:
                bw = max(54, len(ch["hex"]) * 7 + 14)
                if x + bw > w - 18:
                    break
                lbl = "␠" if ch["char"] == " " else ch["char"]
                self._draw_box_on(c, x, 38, bw, 56, lbl, ch["hex"], fill=C_PANEL, outline=C_TEAL_BORDER)
                x += bw + 8
            c.create_text(18, 126, anchor="w", text=f"Returned list[int]: {pv['output'][:22]}", fill=C_TEAL, font=self.mono_sm)
            return

        if kind == "chunks":
            x = 18
            y = 38
            for ch in pv["chunks"][:18]:
                bw = max(56, len(repr(ch)) * 8 + 16)
                if x + bw > w - 18:
                    x = 18
                    y += 56
                self._draw_box_on(c, x, y, bw, 44, repr(ch), f"{len(ch.encode('utf-8'))}B", fill=C_TEAL_BG, outline=C_TEAL_BORDER)
                x += bw + 8
            c.create_text(18, 178, anchor="w", text=f"Compare GPT-2: {pv['gpt2'][:8]}", fill=C_DIM, font=self.mono_sm)
            return

        if kind == "pairs":
            y = 38
            max_cnt = max((p["count"] for p in pv["top_pairs"]), default=1)
            for p in pv["top_pairs"][:6]:
                c.create_text(18, y + 10, anchor="w", text=f"{p['repr']:<14}", fill=C_TEXT, font=self.mono_sm)
                bar_w = max(14, int((w - 220) * (p["count"] / max_cnt)))
                c.create_rectangle(140, y + 2, 140 + bar_w, y + 18, fill=C_TEAL_BG, outline=C_TEAL_BORDER)
                c.create_text(148 + bar_w, y + 10, anchor="w", text=str(p["count"]), fill=C_TEAL, font=self.mono_sm)
                y += 26
            return

        if kind == "merge":
            c.create_text(18, 46, anchor="w", text=f"Merging pair {pv['pair']} -> 256:", fill=C_DIM, font=self.mono_sm)
            for row_i, (lbl, seq) in enumerate([("Before", pv["before"]), ("After", pv["after"])]):
                y = 70 + row_i * 54
                c.create_text(18, y + 20, anchor="w", text=lbl, fill=C_MUTED, font=self.mono_sm)
                x = 84
                for tid in seq[:12]:
                    is_new = tid == 256 and row_i == 1
                    txt = "#256" if tid == 256 else repr(chr(tid)) if tid < 128 else str(tid)
                    self._draw_box_on(
                        c, x, y, 52, 40, txt, f"#{tid}",
                        fill=C_TEAL_BG if is_new else C_PANEL,
                        outline=C_TEAL if is_new else C_BORDER,
                    )
                    x += 58
            return

        if kind == "train_merges":
            x = 18
            y = 42
            for m in pv["merges"][:8]:
                bw = max(124, len(m["merged"]) * 8 + 56)
                if x + bw > w - 18:
                    x = 18
                    y += 58
                self._draw_box_on(
                    c, x, y, bw, 46, f"{m['left']}+{m['right']} -> {m['merged']}", f"ID #{m['new_id']}",
                    fill=C_TEAL_BG, outline=C_TEAL_BORDER,
                )
                x += bw + 10
            return

        if kind == "encode":
            x = 18
            y = 42
            for t in pv["tokens"][:22]:
                bw = max(54, len(t["repr"]) * 8 + 14)
                if x + bw > w - 18:
                    x = 18
                    y += 54
                self._draw_box_on(
                    c, x, y, bw, 42, t["repr"], f"#{t['id']}",
                    fill=C_TEAL_BG if not t["is_base"] else C_PANEL,
                    outline=C_TEAL if not t["is_base"] else C_BORDER,
                )
                x += bw + 8
            return

        if kind == "decode":
            c.create_rectangle(18, 42, w - 18, 96, fill=C_PANEL, outline=C_TEAL_BORDER)
            c.create_text(30, 69, anchor="w", text=repr(pv["decoded"]), fill="#f8fafc", font=self.mono_lg)
            ok = pv["round_trip_exact"]
            c.create_text(
                18, 124, anchor="w",
                text=f"ROUND-TRIP EXACT: {ok}   |   Input IDs ({len(pv['ids'])}): {pv['ids'][:16]}",
                fill="#4ade80" if ok else C_AMBER, font=self.mono_sm,
            )
            return

        # UTF-8 Quest Visualizers
        if kind == "utf8_len":
            x = 18
            for item in pv["items"][:10]:
                bw = max(72, len(item["bits"]) * 6 + 18)
                if x + bw > w - 18:
                    break
                self._draw_box_on(
                    c, x, 42, bw, 58,
                    f"{item['char']} ({item['byte_len']}B)", item["cp"],
                    fill=C_TEAL_BG if item["byte_len"] > 1 else C_PANEL,
                    outline=C_TEAL if item["byte_len"] > 1 else C_BORDER,
                )
                x += bw + 8
            return

        if kind == "utf8_pack":
            y = 38
            for item in pv["packed"][:4]:
                c.create_text(18, y + 18, anchor="w", text=f"{item['char']} {item['cp']}", fill=C_TEAL, font=self.mono_sm)
                x = 132
                for idx, (hx, bn) in enumerate(zip(item["hex"].split(), item["bins"])):
                    self._draw_box_on(
                        c, x, y, 86, 36, hx, bn,
                        fill=C_TEAL_BG if idx == 0 else C_PANEL,
                        outline=C_TEAL if idx == 0 else C_TEAL_BORDER,
                    )
                    x += 94
                y += 44
            return

        if kind == "utf8_str":
            c.create_text(18, 52, anchor="w", text=f"Your bytes : {pv['got_hex'][:78]}", fill=C_TEAL, font=self.mono_sm)
            c.create_text(18, 82, anchor="w", text=f"Reference  : {pv['expected_hex'][:78]}", fill=C_MUTED, font=self.mono_sm)
            c.create_text(
                18, 122, anchor="w",
                text=f"EXACT MATCH WITH .encode('utf-8'): {pv['exact']}",
                fill="#4ade80" if pv["exact"] else C_AMBER, font=self.mono_lg,
            )
            return

        if kind == "utf8_roles":
            x = 18
            y = 42
            for r in pv["roles"][:14]:
                is_lead = r["role"].startswith("lead")
                is_bad = r["role"] == "invalid"
                fill = C_AMBER_BG if is_bad else (C_TEAL_BG if is_lead else C_PANEL)
                bd = C_AMBER if is_bad else (C_TEAL if is_lead else C_BORDER)
                if x + 68 > w - 18:
                    x = 18
                    y += 54
                self._draw_box_on(c, x, y, 62, 44, r["hex"], f"{r['role']}({r['len']})", fill=fill, outline=bd)
                x += 70
            return

        if kind == "utf8_unpack":
            x = 18
            for hx in pv["seq"]:
                self._draw_box_on(c, x, 46, 56, 46, hx, "byte", fill=C_PANEL, outline=C_TEAL_BORDER)
                x += 64
            c.create_text(x + 14, 69, anchor="w", text=f"==>   {pv['cp']}   {pv['char']!r}", fill=C_TEAL, font=self.mono_lg)
            return

        if kind == "utf8_decode_str":
            c.create_text(18, 48, anchor="w", text=f"Input hex: {pv['hex'][:76]}", fill=C_MUTED, font=self.mono_sm)
            c.create_rectangle(18, 70, w - 18, 122, fill=C_PANEL, outline=C_TEAL_BORDER)
            c.create_text(30, 96, anchor="w", text=repr(pv["decoded"]), fill="#f8fafc", font=self.mono_lg)
            c.create_text(
                18, 148, anchor="w",
                text=f"ROUND-TRIP EXACT: {pv['exact']}",
                fill="#4ade80" if pv["exact"] else C_AMBER, font=self.mono_sm,
            )
            return

        if kind == "utf8_stream":
            x = 18
            for row in pv["stream_log"][:12]:
                buf = row["emitted"] == ""
                self._draw_box_on(
                    c, x, 44, 58, 46,
                    row["hex"], "BUF" if buf else repr(row["emitted"]),
                    fill=C_AMBER_BG if buf else C_TEAL_BG,
                    outline=C_AMBER if buf else C_TEAL_BORDER,
                )
                x += 64
            c.create_text(
                18, 124, anchor="w",
                text=f"Stream reassembled: {pv['reassembled']!r}",
                fill="#4ade80", font=self.mono_lg,
            )

    # ------------------------------------------------------------------
    # Presets, Corpus Loading & Simulation
    # ------------------------------------------------------------------

    def _apply_preset(self, preset: str, *, run: bool = True) -> None:
        self._enter_sim_mode()
        self.corpus_preset = preset
        for k, b in self.preset_btns.items():
            b.set_active(k == preset)

        if preset == "tiny":
            self.corpus_docs = get_tiny_corpus()
            self.corpus_label = "Tiny Exact Math ('low' x5, 'lower' x2, 'newest' x6)"
            self.probe_text = "newest lower"
            self.vocab_size = 264
            self.min_frequency = 1
            self.max_detailed = 12
        else:
            docs, label = get_standard_or_fallback_corpus("wikitext2", allow_download=False)
            self.corpus_docs = docs
            self.corpus_label = label
            self.probe_text = "implementation camelCaseVar 12345 🦀!"
            self.vocab_size = 16384 if len(docs) > 1000 else 1536
            self.min_frequency = 2
            self.max_detailed = 3

        self.probe_entry.delete(0, "end")
        self.probe_entry.insert(0, self.probe_text)
        self.vocab_entry.delete(0, "end")
        self.vocab_entry.insert(0, str(self.vocab_size))
        self.pattern_var.set(self.pattern_name)

        if run:
            self._run_simulation()

    def _download_standard(self, name: str) -> None:
        self.corpus_summary_lbl.configure(text=f"Downloading {name} standard corpus...")
        self.root.update_idletasks()
        try:
            download_standard_corpus(name)  # type: ignore[arg-type]
            docs, label = get_standard_or_fallback_corpus(name, allow_download=False)  # type: ignore[arg-type]
            self.corpus_preset = "realistic"
            self.preset_btns["tiny"].set_active(False)
            self.preset_btns["realistic"].set_active(True)
            self.corpus_docs = docs
            self.corpus_label = label
            self.vocab_size = 16384
            self.min_frequency = 2
            self.max_detailed = 3
            self.vocab_entry.delete(0, "end")
            self.vocab_entry.insert(0, str(self.vocab_size))
            self._run_simulation()
        except Exception as exc:  # noqa: BLE001
            self.corpus_summary_lbl.configure(text=f"Download failed: {exc}")

    def _load_corpus_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Training Corpus Text/Code File",
            filetypes=[("Text & Code", "*.txt *.py *.md *.json *.rs *.ts"), ("All files", "*.*")],
        )
        if not path:
            return
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = [ln for ln in f.read().splitlines() if ln.strip()]
        if lines:
            self.corpus_docs = lines
            self.corpus_label = f"File: {path}"
            self.min_frequency = 2
            self.max_detailed = 4
            self._run_simulation()

    def _apply_corpus_edits(self) -> None:
        raw_text = self.corpus_editor.get("1.0", "end").strip()
        lines = [b.strip() for b in raw_text.splitlines() if b.strip()]
        # Only overwrite huge standard corpora if the user actually edited the preview box.
        if self.corpus_preset == "tiny" or len(self.corpus_docs) <= 120:
            if lines:
                self.corpus_docs = lines
                self.corpus_label = "Custom Edited Corpus"
        probe = self.probe_entry.get().strip()
        if probe:
            self.probe_text = probe
        self.pattern_name = self.pattern_var.get()
        try:
            v = int(self.vocab_entry.get().strip())
            self.vocab_size = max(258, min(v, 32768))
        except ValueError:
            pass
        self._toggle_center_view("canvas")
        self._run_simulation()

    def _run_simulation(self) -> None:
        self._stop_play()
        self.telemetry_lbl.configure(text="SIMULATING CORPUS...")
        self.root.update_idletasks()
        self.sim_data = simulate_pipeline(
            self.corpus_docs,
            self.probe_text,
            vocab_size=self.vocab_size,
            pattern=self.pattern_name,
            min_frequency=self.min_frequency,
            max_train_merges_detailed=self.max_detailed,
            corpus_label=self.corpus_label,
        )
        self.step_idx = 0
        self.selected_token_id = None
        self._populate_corpus_widgets()
        self._render_all()

    def _populate_corpus_widgets(self) -> None:
        c = self.sim_data["corpus"]
        prof = summarize_corpus(self.corpus_docs)
        self.corpus_summary_lbl.configure(
            text=(
                f"{c['label']}  |  {c['num_docs']:,} lines  |  {prof.total_bytes:,} bytes  |  "
                f"{c['total_chunks']:,} chunks -> {c['unique_chunks']:,} unique"
            )
        )
        self.corpus_editor.delete("1.0", "end")
        self.corpus_editor.insert("1.0", "\n".join(self.corpus_docs[:120]))

        self.corpus_chunks_text.configure(state="normal")
        self.corpus_chunks_text.delete("1.0", "end")
        self.corpus_chunks_text.insert("1.0", f"{'CHUNK':<20} {'FREQ':>7} {'SHARE':>6}  BYTES\n")
        self.corpus_chunks_text.insert("end", "-" * 48 + "\n")
        for row in c["top_chunks"][:32]:
            b_str = str(row["bytes"][:6])
            self.corpus_chunks_text.insert(
                "end",
                f"{row['repr']:<20} {row['freq']:>7,} {row['pct']:>5.1f}%  {b_str}\n",
            )
        self.corpus_chunks_text.configure(state="disabled")

    # ------------------------------------------------------------------
    # Keybindings & Navigation
    # ------------------------------------------------------------------

    def _bind_keys(self) -> None:
        self.root.bind("<space>", self._on_key_space)
        self.root.bind("<Right>", lambda _e: self._step_next_if_not_editing())
        self.root.bind("<Left>", lambda _e: self._step_prev_if_not_editing())
        self.root.bind("<Home>", lambda _e: self._reset_steps())
        self.root.bind("<v>", lambda _e: self._cycle_right_tab_key())
        self.root.bind("<V>", lambda _e: self._cycle_right_tab_key())
        self.root.bind("<r>", lambda _e: self._trace_selected_token_key())
        self.root.bind("<R>", lambda _e: self._trace_selected_token_key())

    def _is_typing(self) -> bool:
        return isinstance(self.root.focus_get(), (tk.Entry, tk.Text))

    def _on_key_space(self, _evt: tk.Event) -> None:
        if not self._is_typing():
            self._toggle_play()

    def _step_next_if_not_editing(self) -> None:
        if not self._is_typing():
            self._step_next()

    def _step_prev_if_not_editing(self) -> None:
        if not self._is_typing():
            self._step_prev()

    def _cycle_right_tab_key(self) -> None:
        if not self._is_typing():
            order = ["split", "code", "inspector"]
            self._set_right_tab(order[(order.index(self.right_tab) + 1) % len(order)])

    def _trace_selected_token_key(self) -> None:
        if not self._is_typing():
            self._trace_selected_token()

    def _toggle_center_view(self, view: str) -> None:
        self.center_view = "canvas" if self.center_view == view else view
        self.corpus_btn.set_active(self.center_view == "corpus")
        self.learn_btn.set_active(self.center_view == "learn")

        self.canvas.pack_forget()
        self.corpus_frame.pack_forget()
        self.learn_frame.pack_forget()

        if self.center_view == "corpus":
            self.corpus_frame.pack(fill="both", expand=True)
        elif self.center_view == "learn":
            self.learn_frame.pack(fill="both", expand=True)
        else:
            self.canvas.pack(fill="both", expand=True)
            self._render_canvas()

    def _set_right_tab(self, tab: str) -> None:
        self.right_tab = tab
        self._apply_right_tab_layout()
        self._render_right_pane()

    def _apply_right_tab_layout(self) -> None:
        for k, b in self.tab_btns.items():
            b.set_active(k == self.right_tab)
        self.code_box.pack_forget()
        self.insp_box.pack_forget()
        if self.right_tab == "code":
            self.code_box.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        elif self.right_tab == "inspector":
            self.insp_box.pack(fill="both", expand=True, padx=4, pady=(0, 8))
        else:
            self.code_box.pack(fill="x", padx=8, pady=(0, 8))
            self.insp_box.pack(fill="both", expand=True, padx=4, pady=(0, 8))

    def _jump_to_mode(self, mode: str) -> None:
        self._stop_play()
        if self.center_view != "canvas":
            self._toggle_center_view("canvas")
        for idx, s in enumerate(self.sim_data["steps"]):
            if s["mode"] == mode:
                self.step_idx = idx
                self._render_all()
                return

    def _jump_to_stage(self, stage: str) -> None:
        self._stop_play()
        if self.center_view != "canvas":
            self._toggle_center_view("canvas")
        for idx, s in enumerate(self.sim_data["steps"]):
            if s["stage"] == stage:
                self.step_idx = idx
                self._render_all()
                return

    def _step_next(self) -> None:
        self._stop_play()
        if self.step_idx < len(self.sim_data["steps"]) - 1:
            self.step_idx += 1
            self._render_all()

    def _step_prev(self) -> None:
        self._stop_play()
        if self.step_idx > 0:
            self.step_idx -= 1
            self._render_all()

    def _reset_steps(self) -> None:
        self._stop_play()
        self.step_idx = 0
        self._render_all()

    def _jump_end(self) -> None:
        self._stop_play()
        self.step_idx = len(self.sim_data["steps"]) - 1
        self._render_all()

    def _toggle_play(self) -> None:
        if self.playing:
            self._stop_play()
        else:
            if self.step_idx >= len(self.sim_data["steps"]) - 1:
                self.step_idx = 0
            self.playing = True
            self.play_btn.configure(text="Pause")
            self.play_btn.set_active(True)
            self._schedule_tick()

    def _stop_play(self) -> None:
        self.playing = False
        if self.play_after_id is not None:
            self.root.after_cancel(self.play_after_id)
            self.play_after_id = None
        self.play_btn.configure(text="Play")
        self.play_btn.set_active(False)

    def _schedule_tick(self) -> None:
        if not self.playing:
            return
        delay = self.speeds[self.speed_idx][1]
        self.play_after_id = self.root.after(delay, self._tick)

    def _tick(self) -> None:
        if not self.playing:
            return
        if self.step_idx < len(self.sim_data["steps"]) - 1:
            self.step_idx += 1
            self._render_all()
            self._schedule_tick()
        else:
            self._stop_play()

    def _cycle_speed(self) -> None:
        self.speed_idx = (self.speed_idx + 1) % len(self.speeds)
        self.speed_btn.configure(text=self.speeds[self.speed_idx][0])

    def _toggle_guide(self) -> None:
        self.guide_enabled = not self.guide_enabled
        self.guide_btn.set_active(self.guide_enabled)
        if self.guide_enabled:
            self.guide_row.pack(fill="x", before=self.guide_row.master.winfo_children()[1])
        else:
            self.guide_row.pack_forget()

    def _scrub_progress(self, event: tk.Event) -> None:
        self._stop_play()
        w = max(1, self.progress_canvas.winfo_width())
        frac = min(1.0, max(0.0, event.x / w))
        total = len(self.sim_data["steps"])
        self.step_idx = min(total - 1, int(frac * total))
        self._render_all()

    def _trace_selected_token(self) -> None:
        step = self._current_step()
        if self.selected_token_id is None:
            st = step["state"]
            if st.get("winner"):
                self.selected_token_id = st["winner"]["new_id"]
            elif st.get("sequence"):
                merged = [t["id"] for t in st["sequence"] if not t.get("is_base") and not t.get("is_special")]
                self.selected_token_id = merged[0] if merged else st["sequence"][0]["id"]
        self._set_right_tab("inspector")

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _current_step(self) -> dict[str, Any]:
        return self.sim_data["steps"][self.step_idx]

    def _render_all(self) -> None:
        step = self._current_step()
        summary = self.sim_data["summary"]
        corpus = self.sim_data["corpus"]
        total = len(self.sim_data["steps"])

        mb = corpus["total_bytes"] / 1_000_000
        size_str = f"{mb:.1f}MB" if mb >= 0.1 else f"{corpus['total_bytes']}B"
        self.telemetry_lbl.configure(
            text=(
                f"CORPUS {size_str}  |  "
                f"VOCAB {summary['vocab_size']:,}  |  "
                f"MERGES {summary['num_merges']:,}"
            )
        )
        self.cf_lbl.configure(text=f"FLOW:  {step['control_flow']}")
        self.step_counter_lbl.configure(text=f"{self.step_idx + 1} / {total} steps")

        for mode_id, btn in self.mode_btns.items():
            btn.set_active(step["mode"] == mode_id)

        for st_id, (row, lbl) in self.stage_rows.items():
            active = step["stage"] == st_id
            bg = "#132c35" if active else C_PANEL
            fg = "#f8fafc" if active else C_MUTED
            row.configure(bg=bg)
            lbl.configure(bg=bg, fg=fg, font=self.ui_bold if active else self.ui_font)
            row.winfo_children()[0].configure(bg=bg)

        self.prev_btn.set_disabled(self.step_idx == 0)
        self.next_btn.set_disabled(self.step_idx >= total - 1)
        self.step_btn.set_disabled(self.step_idx >= total - 1)

        self.guide_lbl.configure(text=f"GUIDE  |  {step['title']}  —  {step['explanation']}")
        self._render_right_pane()
        self._render_op_table()
        self._render_progress()
        if self.center_view == "canvas":
            self._render_canvas()

    def _render_progress(self) -> None:
        c = self.progress_canvas
        c.delete("all")
        w = c.winfo_width()
        h = c.winfo_height()
        total = max(1, len(self.sim_data.get("steps", [])))
        frac = (self.step_idx + 1) / total
        c.create_rectangle(0, 0, int(w * frac), h, fill=C_TEAL, outline="")

    def _render_op_table(self) -> None:
        step = self._current_step()
        op = step["operation"]
        self.op_badge.configure(text=op["label"])
        self.op_expr.configure(text=op["expr"])

        c = self.op_table_canvas
        c.delete("all")
        w = max(400, c.winfo_width())
        headers = op.get("headers", [])
        rows = op.get("rows", [])
        hl_col = op.get("highlight_col", -1)
        if not headers:
            return

        label_w = 88
        cols = len(headers)
        col_w = min(132, max(64, (w - label_w - 12) // max(1, cols)))
        row_h = 20

        for j, h_txt in enumerate(headers):
            x = label_w + j * col_w
            c.create_text(
                x + 6, 9, text=str(h_txt)[:14], anchor="w", fill=C_DIM, font=("Consolas", 8)
            )

        for r_idx, row in enumerate(rows[:2]):
            y0 = 18 + r_idx * row_h
            row_label = row[0] if row else ""
            c.create_text(4, y0 + 10, text=row_label, anchor="w", fill=C_MUTED, font=("Consolas", 9))
            for j in range(cols):
                val = row[j + 1] if (j + 1) < len(row) else ""
                x0 = label_w + j * col_w
                is_hl = (j == hl_col) and (r_idx == len(rows[:2]) - 1 or len(rows) == 1)
                fill_bg = C_TEAL_BG if is_hl else "#0e1b27"
                bd = C_TEAL_BORDER if is_hl else C_BORDER
                txt_fg = "#f8fafc" if is_hl else C_TEXT
                c.create_rectangle(x0, y0, x0 + col_w - 3, y0 + row_h - 2, fill=fill_bg, outline=bd)
                c.create_text(
                    x0 + 6, y0 + 9, text=str(val)[:13], anchor="w", fill=txt_fg, font=("Consolas", 9)
                )

    def _render_right_pane(self) -> None:
        step = self._current_step()
        code = step["code"]
        cg = step["code_guide"]
        self.code_header.configure(text=f"{code['file']} :: {code['function']}()")

        self.code_text.configure(state="normal")
        self.code_text.delete("1.0", "end")
        for ln in code["lines"]:
            is_active = ln["no"] == code["active_line"]
            prefix = ">> " if is_active else "   "
            line_start = self.code_text.index("end-1c")
            self.code_text.insert("end", f"{prefix}{ln['no']:4d} | ", "lineno")
            self.code_text.insert("end", ln["text"] + "\n")
            if is_active:
                line_end = self.code_text.index("end-1c")
                self.code_text.tag_add("active_line", line_start, line_end)
        self.code_text.configure(state="disabled")

        self.insp_text.configure(state="normal")
        self.insp_text.delete("1.0", "end")

        # Line-by-line Code Explanation
        self.insp_text.insert("end", "WHAT THIS LINE DOES\n", "section")
        self.insp_text.insert("end", f"{cg['what_line_does']}\n\n", "prose")

        self.insp_text.insert("end", "WHY IT WORKS THIS WAY\n", "section")
        self.insp_text.insert("end", f"{cg['why_it_matters']}\n\n", "prose")

        self.insp_text.insert("end", "WHAT HAPPENS NEXT\n", "section")
        self.insp_text.insert("end", f"{cg['next_step']}\n\n", "next")

        self.insp_text.insert("end", "LIVE VARIABLES AT THIS LINE\n", "section")
        for k, v in step["variables"].items():
            self.insp_text.insert("end", f"  {k:<18} ", "key")
            self.insp_text.insert("end", f"{v}\n", "val")

        # Token Merge Tree Inspector
        tid = self.selected_token_id
        vocab_nodes = self.sim_data.get("vocab_nodes", {})
        if tid is None:
            st = step["state"]
            if st.get("winner"):
                tid = st["winner"]["new_id"]
            elif st.get("sequence"):
                for t in st["sequence"]:
                    if not t.get("is_base") and not t.get("is_special"):
                        tid = t["id"]
                        break
                if tid is None and st["sequence"]:
                    tid = st["sequence"][0]["id"]

        node = vocab_nodes.get(tid) or vocab_nodes.get(str(tid)) if tid is not None else None
        if node is not None:
            self.insp_text.insert("end", "\nTRACE TOKEN TO RAW BYTES [R]\n", "section")
            self.insp_text.insert("end", f"  token #{node['id']} {node['repr']}  [{node['hex']}]\n", "val")
            self._write_merge_tree(vocab_nodes, node["id"], indent="  ", depth=0)

        self.insp_text.configure(state="disabled")

    def _write_merge_tree(
        self, vocab_nodes: dict[Any, Any], tid: int, *, indent: str, depth: int
    ) -> None:
        node = vocab_nodes.get(tid) or vocab_nodes.get(str(tid))
        if node is None or depth > 6:
            return
        if node["left"] is None:
            self.insp_text.insert("end", f"{indent}byte #{node['id']} {node['repr']} [{node['hex']}]\n", "key")
            return
        self.insp_text.insert("end", f"{indent}#{node['id']} {node['repr']}\n", "val")
        self._write_merge_tree(vocab_nodes, node["left"], indent=indent + "  ├─ ", depth=depth + 1)
        self._write_merge_tree(vocab_nodes, node["right"], indent=indent + "  └─ ", depth=depth + 1)

    # ------------------------------------------------------------------
    # Center Canvas Visualizers
    # ------------------------------------------------------------------

    def _draw_box_on(
        self,
        canvas: tk.Canvas,
        x: float,
        y: float,
        w: float,
        h: float,
        top_text: str,
        sub_text: str,
        *,
        fill: str = C_PANEL,
        outline: str = C_BORDER,
        top_fg: str = C_TEXT,
        tag: str = "",
    ) -> None:
        canvas.create_rectangle(x, y, x + w, y + h, fill=fill, outline=outline, tags=tag)
        canvas.create_text(
            x + w / 2, y + h * 0.38, text=top_text, fill=top_fg, font=self.mono_sm, tags=tag
        )
        canvas.create_text(
            x + w / 2, y + h * 0.74, text=sub_text, fill=C_DIM, font=("Consolas", 8), tags=tag
        )

    def _draw_node_box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        top_text: str,
        sub_text: str,
        *,
        fill: str = C_PANEL,
        outline: str = C_BORDER,
        top_fg: str = C_TEXT,
        token_id: int | None = None,
    ) -> None:
        tag = f"tok_{token_id}" if token_id is not None else ""
        self._draw_box_on(
            self.canvas, x, y, w, h, top_text, sub_text,
            fill=fill, outline=outline, top_fg=top_fg, tag=tag,
        )
        if token_id is not None:
            self.canvas.tag_bind(tag, "<Button-1>", lambda _e, tid=token_id: self._select_token(tid))

    def _select_token(self, tid: int) -> None:
        self.selected_token_id = tid
        self._render_right_pane()
        self._render_canvas()

    def _render_canvas(self) -> None:
        c = self.canvas
        c.delete("all")
        if not self.sim_data:
            return

        w = max(560, c.winfo_width())
        h = max(360, c.winfo_height())
        step = self._current_step()
        st = step["state"]
        stage = step["stage"]

        c.create_text(
            18, 16,
            text="Click any node to inspect its merge tree  /  Space play  /  [V] code  /  [R] trace",
            anchor="w", fill=C_DIM, font=("Consolas", 8),
        )

        if stage == "corpus_in":
            c.create_text(
                w / 2, 58,
                text=f"INPUT CORPUS: {st['corpus_label']}",
                fill=C_TEAL, font=("Consolas", 10, "bold"),
            )
            stats = [
                ("LINES", f"{st['num_docs']:,}"),
                ("UTF-8 BYTES", f"{st['total_bytes']:,}"),
                ("CHUNKS", f"{st['total_chunks']:,}"),
                ("UNIQUE CHUNKS", f"{st['unique_chunks']:,}"),
            ]
            cw = (w - 96 - 30) / 4
            for i, (lbl, val) in enumerate(stats):
                self._draw_node_box(
                    48 + i * (cw + 10), 92, cw, 62, val, lbl,
                    fill=C_PANEL, outline=C_TEAL_BORDER, top_fg="#ffffff",
                )
            c.create_text(
                w / 2, 186,
                text="MOST FREQUENT CHUNKS COMPETING FOR EARLY MERGES:",
                fill=C_MUTED, font=("Consolas", 9, "bold"),
            )
            x = 48
            y = 210
            for ch in st["top_chunks"][:8]:
                bw = max(92, len(ch["repr"]) * 9 + 24)
                if x + bw > w - 48:
                    x = 48
                    y += 66
                self._draw_node_box(
                    x, y, bw, 52, ch["repr"], f"freq={ch['freq']:,} ({ch['pct']}%)",
                    fill=C_PANEL, outline=C_BORDER, top_fg=C_TEAL,
                )
                x += bw + 10
            return

        if stage == "bytes":
            chars = st["chars"][:20]
            cur_idx = st["char_index"]
            cols = min(10, max(1, (w - 80) // 74))
            start_x = max(32, (w - cols * 74) / 2)
            y0 = 72
            for idx, ch in enumerate(chars):
                row_i, col_i = divmod(idx, cols)
                x = start_x + col_i * 74
                y = y0 + row_i * 78
                is_cur = idx == cur_idx
                is_done = idx <= cur_idx
                is_multi = len(ch["bytes"]) > 1
                fill = C_TEAL_BG if is_cur else ("#102330" if is_done else C_PANEL)
                bd = C_TEAL if is_cur else (C_AMBER if is_multi and is_done else (C_TEAL_BORDER if is_done else C_BORDER))
                label = "␠" if ch["char"] == " " else ch["char"]
                self._draw_node_box(
                    x, y, 66, 60, label, ch["hex"][:11],
                    fill=fill, outline=bd, top_fg="#ffffff" if is_cur else C_TEXT,
                    token_id=ch["bytes"][0] if ch["bytes"] else None,
                )
            c.create_text(
                w / 2, h - 42,
                text=f"BASE BYTE STREAM ({len(st['byte_stream'])} / {st['total_bytes']} bytes): {st['byte_stream'][:18]}"
                + (" ..." if len(st["byte_stream"]) > 18 else ""),
                fill=C_MUTED, font=self.mono_sm,
            )
            return

        if stage == "pretokenize":
            c.create_text(
                w / 2, 60,
                text=f"REGEX PATTERN ({st['pattern_name']}) — CHUNK BOUNDARIES",
                fill=C_MUTED, font=("Consolas", 9, "bold"),
            )
            chunks = st["chunks"]
            active_m = st["active_match"]
            x = 40
            y = 104
            for idx, ch in enumerate(chunks):
                bw = max(62, len(ch["repr"]) * 9 + 18)
                if x + bw > w - 36:
                    x = 40
                    y += 72
                is_act = idx == active_m
                self._draw_node_box(
                    x, y, bw, 52, ch["repr"], f"{len(ch['bytes'])}B",
                    fill=C_TEAL_BG if is_act else C_PANEL,
                    outline=C_TEAL if is_act else C_BORDER,
                    top_fg="#ffffff" if is_act else C_TEXT,
                )
                x += bw + 10
            return

        if stage in ("word_table", "pop_heap", "mint_token", "update_linked", "freeze_vocab"):
            winner = st.get("winner")
            y_words = 70
            if winner:
                cx = w / 2
                l_tok = winner["left"]
                r_tok = winner["right"]
                new_id = winner["new_id"]
                self._draw_node_box(
                    cx - 170, 56, 92, 46, l_tok["repr"][:10], f"#{l_tok['id']}",
                    fill=C_CTRL, outline=C_TEAL_BORDER, token_id=l_tok["id"]
                )
                c.create_text(cx - 64, 79, text="+", fill=C_TEAL, font=self.mono_lg)
                self._draw_node_box(
                    cx - 50, 56, 92, 46, r_tok["repr"][:10], f"#{r_tok['id']}",
                    fill=C_CTRL, outline=C_TEAL_BORDER, token_id=r_tok["id"]
                )
                c.create_text(cx + 60, 79, text="-->", fill=C_TEAL, font=self.mono_lg)
                merged_repr = repr(l_tok["text"] + r_tok["text"])
                self._draw_node_box(
                    cx + 82, 56, 114, 46, merged_repr[:12], f"#{new_id}",
                    fill=C_TEAL_BG, outline=C_TEAL, top_fg="#ffffff", token_id=new_id
                )
                c.create_text(
                    cx, 120,
                    text=f"freq = {winner['count']:,}   |   DOUBLY-LINKED WORD CHAINS (green = touched via pair_chunks)",
                    fill=C_MUTED, font=self.mono_sm,
                )
                y_words = 148
            else:
                heading = (
                    f"VOCABULARY FROZEN: {st['vocab_size']:,} TOKENS ({st['merge_step']:,} MERGES)"
                    if stage == "freeze_vocab"
                    else f"DEDUPLICATED WORD TABLE ({st['unique_chunks']:,} unique chunks)"
                )
                c.create_text(w / 2, 54, text=heading, fill=C_TEAL if stage == "freeze_vocab" else C_MUTED, font=("Consolas", 9, "bold"))

            for w_row in st["words"][:5]:
                touched = w_row["touched"]
                c.create_text(
                    36, y_words + 22,
                    text=f"{w_row['label'][:15]:<15} x{w_row['freq']:,}",
                    anchor="w",
                    fill=C_TEAL if touched else C_DIM,
                    font=self.mono_sm,
                )
                x = 205
                for idx, tok in enumerate(w_row["tokens"][:8]):
                    if x + 64 > w - 28:
                        break
                    if idx > 0:
                        c.create_line(x - 10, y_words + 22, x, y_words + 22, fill=C_TEAL_BORDER if touched else C_BORDER, width=1)
                    is_sel = tok["id"] == self.selected_token_id
                    is_new = winner and tok["id"] == winner["new_id"] and touched
                    fill = C_TEAL_BG if (is_new or is_sel) else ("#10242e" if touched else C_PANEL)
                    bd = C_TEAL if (is_new or is_sel) else (C_TEAL_BORDER if touched else C_BORDER)
                    self._draw_node_box(
                        x, y_words + 2, 60, 40, tok["repr"][:7], f"#{tok['id']}",
                        fill=fill, outline=bd, top_fg="#ffffff" if is_new else C_TEXT,
                        token_id=tok["id"],
                    )
                    x += 70
                y_words += 58
            return

        if stage in ("heap_encode", "special_guard"):
            seq = st["sequence"]
            title_txt = (
                f"CHUNK MIN-HEAP MERGE CHAIN: {st['chunk_text']!r}"
                if stage == "heap_encode"
                else "FULL ENCODED PROMPT (with special control tokens)"
            )
            c.create_text(w / 2, 54, text=title_txt, fill=C_MUTED, font=("Consolas", 9, "bold"))

            x = 36
            y = 92
            for tok in seq[:30]:
                bw = max(56, len(tok["repr"]) * 8 + 16)
                if x + bw > w - 32:
                    x = 36
                    y += 58
                is_new = tok["id"] == st.get("merged_new_id")
                is_spec = tok.get("is_special", False)
                is_sel = tok["id"] == self.selected_token_id
                fill = C_AMBER_BG if is_spec else (C_TEAL_BG if (is_new or is_sel) else ("#10212e" if not tok.get("is_base") else C_PANEL))
                bd = C_AMBER if is_spec else (C_TEAL if (is_new or is_sel) else (C_TEAL_BORDER if not tok.get("is_base") else C_BORDER))
                self._draw_node_box(
                    x, y, bw, 44, tok["repr"][:14], f"#{tok['id']}",
                    fill=fill, outline=bd, top_fg="#ffffff" if (is_new or is_spec) else C_TEXT,
                    token_id=None if is_spec else tok["id"],
                )
                x += bw + 8

            if st.get("heap"):
                hy = max(y + 84, h - 135)
                c.create_text(36, hy, text="MIN-HEAP NEXT CANDIDATES (lowest rank pops first):", anchor="w", fill=C_DIM, font=self.mono_sm)
                hx = 36
                for idx, item in enumerate(st["heap"][:5]):
                    txt = f"#{item['rank']} {item['left']['repr']}+{item['right']['repr']}"
                    bw = max(112, len(txt) * 7 + 18)
                    if hx + bw > w - 32:
                        break
                    self._draw_node_box(
                        hx, hy + 18, bw, 42, txt[:18], f"-> {item['result']['repr']}",
                        fill=C_TEAL_BG if idx == 0 else C_PANEL,
                        outline=C_TEAL if idx == 0 else C_BORDER,
                        token_id=item["rank"],
                    )
                    hx += bw + 10
            elif st.get("security_blocked_example"):
                ex = st["security_blocked_example"]
                sy = max(y + 80, h - 108)
                c.create_rectangle(36, sy, w - 36, sy + 64, fill=C_AMBER_BG, outline=C_AMBER)
                c.create_text(
                    48, sy + 20, anchor="w", fill=C_AMBER, font=("Consolas", 9, "bold"),
                    text=f"PROMPT-INJECTION GUARD: untrusted {ex['input']!r} -> BLOCKED (ValueError)",
                )
                c.create_text(48, sy + 44, anchor="w", fill="#fde68a", font=self.mono_sm, text=ex["error"][:98])
            return

        if stage in ("stream_decode", "metrics"):
            c.create_text(w / 2, 58, text="INCREMENTAL STREAMING UTF-8 DECODER", fill=C_MUTED, font=("Consolas", 9, "bold"))
            c.create_rectangle(44, 88, w - 44, 152, fill=C_PANEL, outline=C_TEAL_BORDER)
            c.create_text(60, 120, anchor="w", text=st["emitted_text"] + "▌", fill="#f8fafc", font=("Consolas", 13))

            buf = st["pending_buffer"]
            buf_fill = C_AMBER_BG if buf else C_TEAL_BG
            buf_bd = C_AMBER if buf else C_TEAL_BORDER
            buf_txt = (
                f"UTF-8 BUFFER: holding incomplete bytes [{' '.join(buf)}] until continuation arrives"
                if buf
                else "UTF-8 BUFFER: clean (all multi-byte sequences complete)"
            )
            c.create_rectangle(44, 174, w - 44, 218, fill=buf_fill, outline=buf_bd)
            c.create_text(60, 196, anchor="w", text=buf_txt, fill=C_AMBER if buf else "#d1fae5", font=self.mono)

            if st.get("metrics"):
                m = st["metrics"]
                cards = [
                    ("BYTES / TOKEN", f"{m['bytes_per_token']:.2f}"),
                    ("FERTILITY", f"{m['fertility']:.2f}"),
                    ("BYTE FALLBACK", f"{m['byte_fallback_rate'] * 100:.1f}%"),
                    ("ROUND-TRIP", "EXACT" if m["round_trip_exact"] else "DIFF"),
                    ("PAD64 VOCAB", f"{m['vocab_size']:,}->{m['padded_vocab_64']:,}"),
                ]
                cw = (w - 88 - 40) / len(cards)
                for idx, (lbl, val) in enumerate(cards):
                    cx0 = 44 + idx * (cw + 10)
                    self._draw_node_box(
                        cx0, 246, cw, 64, val, lbl,
                        fill=C_PANEL, outline=C_TEAL_BORDER, top_fg=C_TEAL,
                    )


def main() -> None:
    root = tk.Tk()
    TokenizerLabApp(root)
    root.mainloop()


def main_quest() -> None:
    """Launch directly into the 7-level Code Your Own Tokenizer quest."""
    root = tk.Tk()
    TokenizerLabApp(root, initial_preset="quest")
    root.mainloop()


def main_utf8_quest() -> None:
    """Launch directly into the 7-level Code Your Own UTF-8 Encoder quest."""
    root = tk.Tk()
    TokenizerLabApp(root, initial_preset="utf8")
    root.mainloop()


if __name__ == "__main__":
    main()
