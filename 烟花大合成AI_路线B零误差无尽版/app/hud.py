"""
Always-on-top, non-focus-stealing, click-through floating status HUD
for 造梦无双 烟花大合成 AI bot.
Displays live phase, move count, detected orbs, AI strategy, and emergency stop tips
without ever stealing focus from Edge or blocking the play box!
"""

from __future__ import annotations

import ctypes
import queue
import threading
import tkinter as tk
from typing import Optional


GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOPMOST = 0x00000008

LEVEL_NAMES = {
    1: "Lv1 蓝",
    2: "Lv2 绿",
    3: "Lv3 金",
    4: "Lv4 粉",
    5: "Lv5 红",
    6: "Lv6 紫",
    7: "Lv7 青",
    8: "Lv8 银",
    9: "Lv9 彩",
    10: "Lv10 炽",
}

PHASE_COLORS = {
    "init": "#38bdf8",      # sky blue
    "wait": "#facc15",      # yellow
    "vision": "#60a5fa",    # blue
    "think": "#c084fc",     # purple
    "click": "#4ade80",     # green
    "rescue": "#ef4444",    # bright emergency red
    "pause": "#f59e0b",     # amber pause
    "done": "#f87171",      # red
}


class StatusHUD:
    """Thread-safe floating HUD overlay positioned in the empty top-left sky area."""

    def __init__(
        self,
        x: int = 38,
        y: int = 128,
        width: int = 740,
        height: int = 210,
        interactive: bool = False,
        compact: bool = False,
    ) -> None:
        self._x = x
        self._y = y
        self._w = width
        self._h = height
        self._interactive = interactive
        self._compact = compact
        self._q: "queue.Queue[Optional[dict]]" = queue.Queue()
        self._ready = threading.Event()
        self._paused = threading.Event()
        self._stop_req = threading.Event()
        self._pause_reason = ""
        self._lock = threading.Lock()
        self.hud_hwnd: int = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._ready.wait(timeout=3.0)

    @property
    def is_paused(self) -> bool:
        return self._paused.is_set()

    @property
    def is_stop_requested(self) -> bool:
        return self._stop_req.is_set()

    @property
    def pause_reason(self) -> str:
        with self._lock:
            return self._pause_reason

    def set_paused(self, paused: bool, reason: str = "") -> None:
        with self._lock:
            if paused:
                self._pause_reason = reason or "已暂停"
                self._paused.set()
            else:
                self._pause_reason = ""
                self._paused.clear()
        try:
            self._q.put_nowait({"_sync_pause": True})
        except Exception:
            pass

    def toggle_pause(self, reason: str = "手动暂停") -> bool:
        with self._lock:
            now_paused = not self._paused.is_set()
            if now_paused:
                self._pause_reason = reason
                self._paused.set()
            else:
                self._pause_reason = ""
                self._paused.clear()
        try:
            self._q.put_nowait({"_sync_pause": True})
        except Exception:
            pass
        return now_paused

    def request_stop(self) -> None:
        self._stop_req.set()
        self._paused.clear()
        try:
            self._q.put_nowait({"_sync_pause": True})
        except Exception:
            pass

    def _run(self) -> None:
        root = tk.Tk()
        root.withdraw()
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        try:
            root.attributes("-alpha", 0.92)
        except Exception:
            pass
        root.configure(bg="#d4af37")  # subtle gold border
        root.geometry(f"{self._w}x{self._h}+{self._x}+{self._y}")

        pad_x = 10 if self._compact else 14
        pad_y = 5 if self._compact else 10
        f_title = -17 if self._compact else -23
        f_btn = -13 if self._compact else -16
        f_stats = -14 if self._compact else -18
        f_phase = -16 if self._compact else -22
        f_detail = -14 if self._compact else -19
        f_strat = -13 if self._compact else -18
        f_foot = -11 if self._compact else -15

        inner = tk.Frame(root, bg="#13152a", padx=pad_x, pady=pad_y)
        inner.pack(fill="both", expand=True, padx=2, pady=2)

        # Row 1: Title + Controls (when interactive) / Stats
        top_row = tk.Frame(inner, bg="#13152a")
        top_row.pack(fill="x")

        lbl_title = tk.Label(
            top_row,
            text="烟花大合成 AI 全自动",
            fg="#fde68a",
            bg="#13152a",
            font=("Microsoft YaHei UI", f_title, "bold"),
            anchor="w",
        )
        lbl_title.pack(side="left")

        btn_pause = None
        btn_stop = None
        if self._interactive:
            btn_stop = tk.Label(
                top_row,
                text=" ⏹ 停止 ",
                fg="#ffffff",
                bg="#b91c1c",
                font=("Microsoft YaHei UI", f_btn, "bold"),
                padx=6 if self._compact else 8,
                pady=2 if self._compact else 3,
                cursor="hand2",
                relief="flat",
            )
            btn_stop.pack(side="right", padx=(5, 0))
            btn_stop.bind("<Button-1>", lambda _e: self.request_stop())
            btn_stop.bind("<Enter>", lambda _e: btn_stop.config(bg="#dc2626"))
            btn_stop.bind("<Leave>", lambda _e: btn_stop.config(bg="#b91c1c"))

            btn_pause = tk.Label(
                top_row,
                text=" ⏸ 暂停 (F9) ",
                fg="#ffffff",
                bg="#d97706",
                font=("Microsoft YaHei UI", f_btn, "bold"),
                padx=7 if self._compact else 10,
                pady=2 if self._compact else 3,
                cursor="hand2",
                relief="flat",
            )
            btn_pause.pack(side="right", padx=(5, 0))
            btn_pause.bind("<Button-1>", lambda _e: self.toggle_pause("已点击暂停按钮"))

            lbl_stats = tk.Label(
                inner,
                text="准备中...",
                fg="#cbd5e1",
                bg="#13152a",
                font=("Microsoft YaHei UI", f_stats, "bold"),
                anchor="w",
            )
            lbl_stats.pack(fill="x", pady=(2, 0))
        else:
            lbl_stats = tk.Label(
                top_row,
                text="准备中...",
                fg="#cbd5e1",
                bg="#13152a",
                font=("Microsoft YaHei UI", f_stats, "bold"),
                anchor="e",
            )
            lbl_stats.pack(side="right")

        # Row 2: Live phase indicator badge + action text
        phase_row = tk.Frame(inner, bg="#13152a", pady=2 if self._compact else 5)
        phase_row.pack(fill="x")

        lbl_dot = tk.Label(
            phase_row,
            text="●",
            fg="#38bdf8",
            bg="#13152a",
            font=("Microsoft YaHei UI", f_phase, "bold"),
        )
        lbl_dot.pack(side="left", padx=(0, 6))

        lbl_phase = tk.Label(
            phase_row,
            text="正在校准游戏界面...",
            fg="#ffffff",
            bg="#13152a",
            font=("Microsoft YaHei UI", f_phase, "bold"),
            anchor="w",
        )
        lbl_phase.pack(side="left", fill="x", expand=True)

        # Row 3: Orbs & Strategy detail
        lbl_detail = tk.Label(
            inner,
            text="等待画面识别...",
            fg="#e2e8f0",
            bg="#13152a",
            font=("Microsoft YaHei UI", f_detail),
            anchor="w",
            justify="left",
        )
        lbl_detail.pack(fill="x", pady=(1, 1))

        # Row 4: Strategy reasoning
        lbl_strategy = tk.Label(
            inner,
            text="策略：大球靠边沉底 · 阶梯连锁 · 严防压小球",
            fg="#93c5fd",
            bg="#13152a",
            font=("Microsoft YaHei UI", f_strat),
            anchor="w",
            justify="left",
        )
        lbl_strategy.pack(fill="x", pady=(0, 2))

        # Row 5: Footer timing + Failsafe reminder
        lbl_footer = tk.Label(
            inner,
            text="暂停/继续：点按钮或按 F9  |  停止：点按钮或按 F8",
            fg="#94a3b8",
            bg="#13152a",
            font=("Microsoft YaHei UI", f_foot),
            anchor="w",
        )
        lbl_footer.pack(fill="x")

        # Apply Win32 WS_EX_NOACTIVATE BEFORE showing so it NEVER steals focus!
        # In interactive mode, omit WS_EX_TRANSPARENT so the Pause/Resume & Stop buttons are clickable.
        root.update_idletasks()
        try:
            hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
            if not hwnd:
                hwnd = root.winfo_id()
            self.hud_hwnd = int(hwnd)
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            extra_flags = WS_EX_LAYERED | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TOPMOST
            if not self._interactive:
                extra_flags |= WS_EX_TRANSPARENT
            new_style = style | extra_flags
            ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, new_style)
            # SW_SHOWNOACTIVATE = 4
            ctypes.windll.user32.ShowWindow(hwnd, 4)
        except Exception:
            root.deiconify()

        self._ready.set()

        def _refresh_pause_ui() -> None:
            if not self._interactive or btn_pause is None:
                return
            if self._paused.is_set():
                btn_pause.config(text=" ▶ 继续 (F9) ", bg="#16a34a")
                root.configure(bg="#f59e0b")
            else:
                btn_pause.config(text=" ⏸ 暂停 (F9) ", bg="#d97706")
                root.configure(bg="#d4af37")

        def poll() -> None:
            latest = None
            sync_pause = False
            stop_now = False
            try:
                while True:
                    item = self._q.get_nowait()
                    if item is None:
                        stop_now = True
                        break
                    if item.get("_sync_pause"):
                        sync_pause = True
                    else:
                        latest = item
            except queue.Empty:
                pass

            if stop_now:
                try:
                    root.destroy()
                except Exception:
                    pass
                return

            if sync_pause:
                _refresh_pause_ui()

            if latest is not None:
                phase_kind = latest.get("phase_kind", "init")
                lbl_dot.config(fg=PHASE_COLORS.get(phase_kind, "#38bdf8"))
                if "stats" in latest:
                    lbl_stats.config(text=latest["stats"])
                if "phase" in latest:
                    lbl_phase.config(text=latest["phase"])
                if "detail" in latest:
                    lbl_detail.config(text=latest["detail"])
                if "strategy" in latest:
                    lbl_strategy.config(text=latest["strategy"])
                if "footer" in latest:
                    lbl_footer.config(text=latest["footer"])
                _refresh_pause_ui()

            root.after(40, poll)

        root.after(40, poll)
        root.mainloop()
        # Destroy Tk references inside the Tk thread to avoid Tcl_AsyncDelete on exit
        del lbl_title, lbl_stats, lbl_dot, lbl_phase, lbl_detail, lbl_strategy, lbl_footer, btn_pause, btn_stop, phase_row, top_row, inner, root
        import gc
        gc.collect()

    def update(
        self,
        *,
        phase_kind: str = "init",
        phase: Optional[str] = None,
        stats: Optional[str] = None,
        detail: Optional[str] = None,
        strategy: Optional[str] = None,
        footer: Optional[str] = None,
    ) -> None:
        payload: dict = {"phase_kind": phase_kind}
        if phase is not None:
            payload["phase"] = phase
        if stats is not None:
            payload["stats"] = stats
        if detail is not None:
            payload["detail"] = detail
        if strategy is not None:
            payload["strategy"] = strategy
        if footer is not None:
            payload["footer"] = footer
        try:
            self._q.put_nowait(payload)
        except Exception:
            pass

    def close(self) -> None:
        try:
            self._q.put_nowait(None)
        except Exception:
            pass
        self._thread.join(timeout=1.5)
