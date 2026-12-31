"""
造梦无双 · 烟花大合成 AI（路线B 零误差无尽版）
独立中文图形化控制台：
  - 支持 2560x1600 与 1920x1080（自动检测分辨率与系统缩放）
  - 一键用 Edge 打开游戏页 / 实时检测游戏窗口
  - 支持「无尽零误差冲分（没结束就一直打）」与自定义目标分模式
  - 内置悬浮状态栏「⏸ 暂停 (F9) / ▶ 继续 (F9)」与「⏹ 停止 (F8)」
"""

from __future__ import annotations

import ctypes
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import messagebox, scrolledtext

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOGS_DIR = os.path.join(BASE_DIR, "logs")
RUNNER_SCRIPT = os.path.join(BASE_DIR, "route_b_live.py")

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import controller  # noqa: E402 (enables Per-Monitor DPI awareness)


def _get_dpi_percent() -> int:
    try:
        dpi = ctypes.windll.user32.GetDpiForSystem()
        return int(round(dpi * 100.0 / 96.0))
    except Exception:
        return 100


class RouteBLauncherApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("造梦无双 · 烟花大合成 AI（路线B 零误差无尽版）｜作者：酥吸吸苏西")
        self.root.configure(bg="#0f1224")
        sw, sh = controller.get_screen_size()
        self.screen_w, self.screen_h = sw, sh
        self.dpi_pct = _get_dpi_percent()
        dpi_scale = max(1.0, self.dpi_pct / 100.0)
        win_w = min(int(sw * 0.90), max(int(720 * dpi_scale), int(sw * 0.44)))
        win_h = min(int(sh * 0.88), max(int(640 * dpi_scale), int(sh * 0.62)))
        self.root.minsize(min(int(640 * dpi_scale), win_w), min(int(540 * dpi_scale), win_h))
        wx = max(20, (sw - win_w) // 2)
        wy = max(20, (sh - win_h) // 2)
        self.root.geometry(f"{win_w}x{win_h}+{wx}+{wy}")

        self.proc: subprocess.Popen | None = None
        self.log_q: "queue.Queue[tuple[str, str]]" = queue.Queue()
        self.running = False

        self.mode_var = tk.StringVar(value="endless")
        self.hud_var = tk.BooleanVar(value=True)
        self.save_debug_var = tk.BooleanVar(value=False)

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll_edge_status()
        self._poll_logs()

    def _build_ui(self) -> None:
        bg = "#0f1224"
        card = "#171c36"
        fg = "#f1f5f9"
        muted = "#94a3b8"
        gold = "#fde68a"

        # Header
        hdr = tk.Frame(self.root, bg=bg, padx=18, pady=12)
        hdr.pack(fill="x")
        hdr_top = tk.Frame(hdr, bg=bg)
        hdr_top.pack(fill="x")
        tk.Label(
            hdr_top,
            text="🎆 造梦无双 · 烟花大合成 AI（路线B 零误差无尽版）",
            bg=bg,
            fg=gold,
            font=("Microsoft YaHei UI", 14, "bold"),
            anchor="w",
        ).pack(side="left")
        tk.Label(
            hdr_top,
            text=" ★ 作者：酥吸吸苏西 ★ ",
            bg="#f59e0b",
            fg="#0f1224",
            font=("Microsoft YaHei UI", 11, "bold"),
            padx=10,
            pady=3,
        ).pack(side="right")
        tk.Label(
            hdr,
            text="原创制作与分享：酥吸吸苏西  ｜  纯视觉识别 + 1:1 物理数字孪生 + 50ms 种子反推（实机 30,336 分 · 双 10 消×12）",
            bg=bg,
            fg="#fcd34d",
            font=("Microsoft YaHei UI", 9, "bold"),
            anchor="w",
        ).pack(fill="x", pady=(4, 0))

        # Card 1: Screen Resolution + Edge Status
        c1 = tk.Frame(self.root, bg=card, padx=14, pady=10, highlightbackground="#2b335a", highlightthickness=1)
        c1.pack(fill="x", padx=18, pady=(0, 10))

        res_ok = (self.screen_w, self.screen_h) in ((2560, 1600), (1920, 1080))
        res_txt = (
            f"🖥 当前屏幕：{self.screen_w}×{self.screen_h}（缩放 {self.dpi_pct}%）"
            + ("  ✅ 已认证最佳适配" if res_ok else "  ℹ️ 将自动按当前屏幕比例自适应校准")
        )
        tk.Label(
            c1,
            text=res_txt,
            bg=card,
            fg="#38bdf8" if res_ok else "#fbbf24",
            font=("Microsoft YaHei UI", 9, "bold"),
            anchor="w",
        ).pack(fill="x", pady=(0, 5))

        c1_row = tk.Frame(c1, bg=card)
        c1_row.pack(fill="x")
        self.edge_status_lbl = tk.Label(
            c1_row,
            text="⏳ 正在检测 Microsoft Edge 游戏窗口...",
            bg=card,
            fg="#facc15",
            font=("Microsoft YaHei UI", 10, "bold"),
            anchor="w",
        )
        self.edge_status_lbl.pack(side="left", fill="x", expand=True)

        tk.Button(
            c1_row,
            text="🌐 用 Edge 打开 4399 游戏页",
            command=self._open_edge_game,
            bg="#2563eb",
            fg="#ffffff",
            activebackground="#1d4ed8",
            activeforeground="#ffffff",
            relief="flat",
            padx=12,
            pady=4,
            cursor="hand2",
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(side="right")

        tk.Label(
            c1,
            text="提示：请最大化 Edge 窗口、保持网页 100% 缩放（按 Ctrl+0），并进入《烟花大合成》主界面后再点开始。",
            bg=card,
            fg=muted,
            font=("Microsoft YaHei UI", 9),
            anchor="w",
        ).pack(fill="x", pady=(5, 0))

        # Card 2: Mode & Options
        c2 = tk.Frame(self.root, bg=card, padx=14, pady=10, highlightbackground="#2b335a", highlightthickness=1)
        c2.pack(fill="x", padx=18, pady=(0, 10))

        tk.Label(
            c2,
            text="冲分模式",
            bg=card,
            fg=gold,
            font=("Microsoft YaHei UI", 10, "bold"),
            anchor="w",
        ).pack(fill="x", pady=(0, 4))

        modes = [
            ("endless", "♾️ 无尽零误差冲分（推荐：没结束就一直打，每 +15,000 分零误差无缝续段）"),
            ("20000", "🎯 冲刺 20,000 分达标自动停（约 60 分钟 · 双 10 消除×8）"),
            ("10000", "⚡ 冲刺 10,000 分达标自动停（约 32 分钟 · 双 10 消除×4）"),
        ]
        for val, label in modes:
            tk.Radiobutton(
                c2,
                text=label,
                variable=self.mode_var,
                value=val,
                bg=card,
                fg=fg,
                selectcolor="#0f1224",
                activebackground=card,
                activeforeground=gold,
                font=("Microsoft YaHei UI", 9),
                anchor="w",
            ).pack(fill="x", pady=1)

        opt_row = tk.Frame(c2, bg=card)
        opt_row.pack(fill="x", pady=(8, 0))
        tk.Checkbutton(
            opt_row,
            text="显示悬浮状态栏（带 ⏸ 暂停 / ▶ 继续 / ⏹ 停止 按钮）",
            variable=self.hud_var,
            bg=card,
            fg=fg,
            selectcolor="#0f1224",
            activebackground=card,
            activeforeground=fg,
            font=("Microsoft YaHei UI", 9),
        ).pack(side="left", padx=(0, 14))

        tk.Checkbutton(
            opt_row,
            text="额外保存每 50 步过程截图",
            variable=self.save_debug_var,
            bg=card,
            fg=muted,
            selectcolor="#0f1224",
            activebackground=card,
            activeforeground=fg,
            font=("Microsoft YaHei UI", 9),
        ).pack(side="left")

        # Action Buttons
        btn_row = tk.Frame(self.root, bg=bg, padx=18, pady=4)
        btn_row.pack(fill="x")

        self.start_btn = tk.Button(
            btn_row,
            text="🚀 开始全自动冲分",
            command=self._start_bot,
            bg="#16a34a",
            fg="#ffffff",
            activebackground="#15803d",
            activeforeground="#ffffff",
            relief="flat",
            padx=18,
            pady=8,
            cursor="hand2",
            font=("Microsoft YaHei UI", 11, "bold"),
        )
        self.start_btn.pack(side="left", padx=(0, 10))

        self.stop_btn = tk.Button(
            btn_row,
            text="⏹ 停止运行 (F8)",
            command=self._stop_bot,
            bg="#dc2626",
            fg="#ffffff",
            activebackground="#b91c1c",
            activeforeground="#ffffff",
            disabledforeground="#94a3b8",
            relief="flat",
            padx=14,
            pady=8,
            state="disabled",
            cursor="hand2",
            font=("Microsoft YaHei UI", 10, "bold"),
        )
        self.stop_btn.pack(side="left", padx=(0, 10))

        tk.Button(
            btn_row,
            text="📂 打开战绩截图目录",
            command=self._open_logs_dir,
            bg="#334155",
            fg="#e2e8f0",
            activebackground="#475569",
            activeforeground="#ffffff",
            relief="flat",
            padx=12,
            pady=8,
            cursor="hand2",
            font=("Microsoft YaHei UI", 9),
        ).pack(side="right")

        # Safety & Pause Banner
        tk.Label(
            self.root,
            text="⏸ 随时暂停/继续：点悬浮栏按钮或按 F9（切屏/甩左上角自动暂停防丢进度，防 ESC 误触） | ⏹ 结束：点停止或按 F8",
            bg=bg,
            fg="#38bdf8",
            font=("Microsoft YaHei UI", 9),
            anchor="w",
            padx=18,
        ).pack(fill="x", pady=(4, 4))

        # Live Log Box
        log_frame = tk.Frame(self.root, bg=bg)
        log_frame.pack(fill="both", expand=True, padx=18, pady=(0, 14))

        self.log_box = scrolledtext.ScrolledText(
            log_frame,
            bg="#090b16",
            fg="#cbd5e1",
            insertbackground="#ffffff",
            font=("Consolas", 9),
            relief="flat",
            wrap="word",
            state="disabled",
        )
        self.log_box.pack(fill="both", expand=True)
        self.log_box.tag_config("gold", foreground="#fde047")
        self.log_box.tag_config("green", foreground="#4ade80")
        self.log_box.tag_config("cyan", foreground="#38bdf8")
        self.log_box.tag_config("amber", foreground="#fbbf24")
        self.log_box.tag_config("red", foreground="#f87171")

        self._append_log("★ 本工具由【酥吸吸苏西】原创制作与分享 — 路线B 零误差引擎已就绪！\n", "gold")
        self._append_log("🎉 在 Edge 打开游戏并进入主画面后，点击「🚀 开始全自动冲分」即可。\n", "green")
        self._append_log("💡 提示：第 15 步反推种子后会进行 ~60 秒深度全盘规划，规划完成后立即开启零漂移高速落子。\n", "cyan")

    def _append_log(self, text: str, tag: str = "") -> None:
        self.log_box.configure(state="normal")
        if tag:
            self.log_box.insert("end", text, tag)
        else:
            self.log_box.insert("end", text)
        if int(self.log_box.index("end-1c").split(".")[0]) > 1500:
            self.log_box.delete("1.0", "350.0")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _open_edge_game(self) -> None:
        controller.open_game_in_edge()
        self._append_log("[INFO] 已调用 Edge 打开 4399《造梦无双·烟花大合成》，请最大化窗口并进入游戏画面。\n", "cyan")

    def _open_logs_dir(self) -> None:
        os.makedirs(LOGS_DIR, exist_ok=True)
        try:
            os.startfile(LOGS_DIR)
        except Exception:
            messagebox.showinfo("截图目录", LOGS_DIR)

    def _poll_edge_status(self) -> None:
        try:
            hwnd, exact, title = controller.find_edge_game_window_info()
            if hwnd and exact:
                short_t = title[:24] + ("…" if len(title) > 24 else "")
                self.edge_status_lbl.config(
                    text=f"✅ 已检测到 Edge 游戏窗口（{short_t}），随时可开始！",
                    fg="#4ade80",
                )
            elif hwnd:
                self.edge_status_lbl.config(
                    text="ℹ️ 已检测到 Edge 窗口 —— 请确认当前标签页为《烟花大合成》游戏画面",
                    fg="#38bdf8",
                )
            else:
                self.edge_status_lbl.config(
                    text="⚠️ 未检测到 Microsoft Edge 窗口 —— 请点击右侧按钮打开游戏页",
                    fg="#fbbf24",
                )
        except Exception:
            pass
        self.root.after(1500, self._poll_edge_status)

    def _start_bot(self) -> None:
        if self.running:
            return
        hwnd = controller.find_edge_game_window()
        if hwnd is None:
            if messagebox.askyesno(
                "未检测到 Edge 游戏窗口",
                "还没有检测到正在运行《造梦无双·烟花大合成》的 Edge 浏览器窗口。\n\n是否现在自动用 Edge 打开游戏页面？",
            ):
                self._open_edge_game()
            return

        mode = self.mode_var.get()
        target_score = 0 if mode == "endless" else int(mode)
        py_exe = sys.executable
        if py_exe.lower().endswith("pythonw.exe"):
            cand_py = py_exe[:-5] + ".exe"
            if os.path.exists(cand_py):
                py_exe = cand_py

        cmd = [
            py_exe, "-u", RUNNER_SCRIPT,
            "--target-score", str(target_score),
            "--segment-gain", "15000",
            "--countdown", "1.5",
            "--drift-tol", "55.0",
            "--save-every", "50" if self.save_debug_var.get() else "0",
        ]
        if not self.hud_var.get():
            cmd.append("--no-hud")

        self.running = True
        self.start_btn.config(state="disabled", text="⏳ 全自动运行中...")
        self.stop_btn.config(state="normal")
        self._append_log("\n" + "=" * 64 + "\n", "cyan")
        mode_lbl = "无尽冲分（没结束就一直打）" if target_score == 0 else f"目标 {target_score:,} 分"
        self._append_log(f"🚀 启动路线B 零误差冲分（{mode_lbl}）...\n", "green")

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self.proc = subprocess.Popen(
                cmd,
                cwd=BASE_DIR,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                creationflags=creationflags,
            )
        except Exception as e:
            self.running = False
            self.start_btn.config(state="normal", text="🚀 开始全自动冲分")
            self.stop_btn.config(state="disabled")
            self._append_log(f"[ERROR] 启动失败：{e}\n", "red")
            return

        threading.Thread(target=self._reader_thread, args=(self.proc,), daemon=True).start()

    def _reader_thread(self, proc: subprocess.Popen) -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                tag = ""
                if any(k in line for k in ("DOUBLE_LV10_VANISH", "VICTORY", "MILESTONE", "PLAN HIT", "ENDLESS-CHAIN")):
                    tag = "gold"
                elif any(k in line for k in ("SEED LOCKED", "TWIN-LOCK", "RESCUE-SAVED", "SUMMARY", "RESUMED")):
                    tag = "green"
                elif "PAUSED" in line:
                    tag = "amber"
                elif any(k in line for k in ("ERROR", "STOPPED", "WARN", "GAME OVER")):
                    tag = "red"
                elif any(k in line for k in ("HOVER-CALIB", "PLAN READY", "REPLAN")):
                    tag = "cyan"
                self.log_q.put(("line", f"{tag}\t{line}"))
        except Exception as e:
            self.log_q.put(("line", f"red\t[ERROR] 读取日志异常：{e}\n"))
        finally:
            rc = proc.wait()
            self.log_q.put(("done", str(rc)))

    def _poll_logs(self) -> None:
        try:
            while True:
                kind, payload = self.log_q.get_nowait()
                if kind == "line":
                    tag, msg = payload.split("\t", 1)
                    self._append_log(msg, tag)
                elif kind == "done":
                    self.running = False
                    self.proc = None
                    self.start_btn.config(state="normal", text="🚀 开始全自动冲分")
                    self.stop_btn.config(state="disabled")
                    self._append_log("⏹ 运行已结束（可随时再次点击「🚀 开始全自动冲分」）。\n", "cyan")
        except queue.Empty:
            pass
        self.root.after(60, self._poll_logs)

    def _stop_bot(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self._append_log("[STOPPED] 正在停止运行...\n", "red")
            try:
                self.proc.terminate()
            except Exception:
                pass

    def _on_close(self) -> None:
        self._stop_bot()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    RouteBLauncherApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
