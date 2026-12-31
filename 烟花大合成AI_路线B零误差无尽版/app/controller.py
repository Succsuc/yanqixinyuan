"""
Safe Win32 Screen Capture & Mouse Controller for Edge (造梦无双 烟花大合成).
Features:
- Per-Monitor DPI awareness so screen pixels match mouse coordinates 1:1.
- Triple failsafe: ESC key, F8 key, top-left screen corner (x<15, y<15),
  plus foreground-window guard (never clicks outside Edge!).
- Uses SendInput (MOUSEEVENTF_ABSOLUTE) so HTML5/canvas reliably receives pointermove + click.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import win32con
import win32gui
import win32ui
from PIL import Image, ImageGrab


# Enable Per-Monitor DPI awareness immediately
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

user32 = ctypes.windll.user32

# Win32 SendInput structs
INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000

VK_ESCAPE = 0x1B
VK_PAUSE = 0x13
VK_F8 = 0x77
VK_F9 = 0x78


class PauseRequested(Exception):
    """Raised in interactive pause mode when user pauses, moves to corner, or switches windows."""
    pass


# Optional interactive pause-mode state (disabled by default for full backward compatibility with bot.py)
_PAUSE_MODE: bool = False
_HUD_REF = None
_LAST_HOTKEY_T: float = 0.0
_PREV_F9_DOWN: bool = False


def configure_pause_mode(enabled: bool, hud_ref=None) -> None:
    """Enable/disable interactive Pause/Resume mode (F9 / Pause / HUD button; F8 / Stop button terminates)."""
    global _PAUSE_MODE, _HUD_REF, _LAST_HOTKEY_T, _PREV_F9_DOWN
    _PAUSE_MODE = bool(enabled)
    _HUD_REF = hud_ref
    _LAST_HOTKEY_T = 0.0
    _PREV_F9_DOWN = False


def poll_pause_hotkey() -> None:
    """Poll F9 / Pause key (edge-triggered with debounce) and toggle HUD pause state."""
    global _LAST_HOTKEY_T, _PREV_F9_DOWN
    if not _PAUSE_MODE or _HUD_REF is None:
        return
    down = bool((user32.GetAsyncKeyState(VK_F9) & 0x8000) or (user32.GetAsyncKeyState(VK_PAUSE) & 0x8000))
    now = time.perf_counter()
    if down and not _PREV_F9_DOWN and (now - _LAST_HOTKEY_T) >= 0.35:
        _LAST_HOTKEY_T = now
        _HUD_REF.toggle_pause("按 F9 键暂停")
    _PREV_F9_DOWN = down


def check_hard_stop() -> Optional[str]:
    """Return a stop reason ONLY for explicit hard termination (F8 or HUD Stop button in pause mode)."""
    if _PAUSE_MODE:
        if _HUD_REF is not None and _HUD_REF.is_stop_requested:
            return "用户点击停止按钮"
        if user32.GetAsyncKeyState(VK_F8) & 0x8000:
            return "用户按 F8 停止"
        return None
    return check_emergency_stop()


def check_guard(hwnd: Optional[int] = None, focus_msg: str = "Edge 窗口切至后台（已自动暂停）", check_focus: bool = True) -> None:
    """
    Unified failsafe & pause guard:
    - Legacy mode (`_PAUSE_MODE=False`): identical to old ESC/F8/corner/focus InterruptedError.
    - Pause mode (`_PAUSE_MODE=True`):
        * F8 or HUD Stop button -> InterruptedError (terminates cleanly).
        * F9 / Pause key or HUD Pause button -> PauseRequested.
        * Top-left corner or losing Edge focus -> auto-pauses (PauseRequested), NEVER kills progress!
        * Accidental ESC key is safely ignored (no longer aborts a 10,000+ pt run!).
    """
    if not _PAUSE_MODE:
        reason = check_emergency_stop()
        if reason:
            raise InterruptedError(reason)
        if check_focus and hwnd is not None and not is_window_foreground(hwnd):
            raise InterruptedError(focus_msg)
        return

    hard = check_hard_stop()
    if hard:
        raise InterruptedError(hard)

    poll_pause_hotkey()

    if _HUD_REF is not None and _HUD_REF.is_paused:
        raise PauseRequested(_HUD_REF.pause_reason or "已暂停")

    cx, cy = get_cursor_pos()
    if cx <= 14 and cy <= 14:
        msg = f"鼠标移至左上角 ({cx},{cy}) 自动暂停"
        if _HUD_REF is not None:
            _HUD_REF.set_paused(True, msg)
        raise PauseRequested(msg)

    if check_focus and hwnd is not None:
        fg = int(win32gui.GetForegroundWindow())
        hud_hwnd = int(getattr(_HUD_REF, "hud_hwnd", 0)) if _HUD_REF is not None else 0
        if fg != int(hwnd) and (hud_hwnd == 0 or fg != hud_hwnd):
            if _HUD_REF is not None:
                _HUD_REF.set_paused(True, focus_msg)
            raise PauseRequested(focus_msg)


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", INPUT_UNION)]


def get_screen_size() -> Tuple[int, int]:
    return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))


def get_cursor_pos() -> Tuple[int, int]:
    pt = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return int(pt.x), int(pt.y)


def check_emergency_stop() -> Optional[str]:
    """Return a stop reason string if ESC, F8, or top-left corner failsafe is triggered."""
    if user32.GetAsyncKeyState(VK_ESCAPE) & 0x8000:
        return "Emergency stop: ESC key pressed"
    if user32.GetAsyncKeyState(VK_F8) & 0x8000:
        return "Emergency stop: F8 key pressed"
    cx, cy = get_cursor_pos()
    if cx <= 14 and cy <= 14:
        return f"Emergency stop: mouse moved to top-left corner ({cx}, {cy})"
    return None


def get_work_area_bottom() -> int:
    """Return physical pixel Y of the primary monitor work-area bottom (top of Windows taskbar)."""
    rect = wintypes.RECT()
    if user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):  # SPI_GETWORKAREA
        return int(rect.bottom)
    return get_screen_size()[1]


def find_edge_game_window_info(
    title_keywords: Tuple[str, ...] = ("造梦无双", "4399", "焰启新元"),
) -> Tuple[Optional[int], bool, str]:
    """Return (hwnd, is_exact_game_match, title) for visible Edge browser windows."""
    exact: list[Tuple[int, str]] = []
    any_edge: list[Tuple[int, str]] = []

    def cb(hwnd, _):
        if win32gui.IsWindowVisible(hwnd):
            title = win32gui.GetWindowText(hwnd) or ""
            if "Edge" in title:
                any_edge.append((hwnd, title))
                for kw in title_keywords:
                    if kw in title:
                        exact.append((hwnd, title))
                        break

    win32gui.EnumWindows(cb, None)
    if exact:
        return exact[0][0], True, exact[0][1]
    if any_edge:
        return any_edge[0][0], False, any_edge[0][1]
    return None, False, ""


def open_game_in_edge(url: str = "https://www.4399.com/flash/210650.htm") -> None:
    """Launch the 4399 game page directly in Microsoft Edge."""
    import os
    import subprocess
    edge_cands = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for exe in edge_cands:
        if os.path.exists(exe):
            try:
                subprocess.Popen([exe, url])
                return
            except Exception:
                pass
    try:
        os.startfile(f"microsoft-edge:{url}")
    except Exception:
        import webbrowser
        webbrowser.open(url)


def find_edge_game_window(title_keywords: Tuple[str, ...] = ("造梦无双", "4399", "焰启新元")) -> Optional[int]:
    """Find the visible Edge browser window running the game."""
    hwnd, exact, _ = find_edge_game_window_info(title_keywords)
    return hwnd if exact else None


def is_window_foreground(hwnd: int) -> bool:
    return int(win32gui.GetForegroundWindow()) == int(hwnd)


def bring_to_foreground(hwnd: int, wait_s: float = 0.35) -> bool:
    """Bring the Edge window to the foreground reliably on Windows."""
    if win32gui.IsIconic(hwnd):
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
    else:
        win32gui.ShowWindow(hwnd, win32con.SW_SHOW)

    for attempt in range(3):
        fg = win32gui.GetForegroundWindow()
        if fg == hwnd:
            break
        cur_tid = ctypes.windll.kernel32.GetCurrentThreadId()
        fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
        attached = False
        if fg_tid and fg_tid != cur_tid:
            attached = bool(user32.AttachThreadInput(fg_tid, cur_tid, True))
        try:
            if attempt >= 1:
                user32.keybd_event(0x12, 0, 0, 0)
                user32.keybd_event(0x12, 0, 2, 0)
                try:
                    user32.SwitchToThisWindow(hwnd, True)
                except Exception:
                    pass
            user32.BringWindowToTop(hwnd)
            try:
                win32gui.SetForegroundWindow(hwnd)
            except Exception:
                user32.SetForegroundWindow(hwnd)
        finally:
            if attached:
                user32.AttachThreadInput(fg_tid, cur_tid, False)
        time.sleep(0.15)
        if not is_window_foreground(hwnd) and attempt == 2 and not win32gui.IsIconic(hwnd):
            # Raise Edge cleanly above non-topmost windows, then click a verified Edge pixel
            # to dismiss any lingering Shell flyout (e.g. Quick Settings) and focus Edge.
            try:
                win32gui.SetWindowPos(
                    hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0,
                    win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_SHOWWINDOW,
                )
                win32gui.SetWindowPos(
                    hwnd, win32con.HWND_NOTOPMOST, 0, 0, 0, 0,
                    win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_SHOWWINDOW,
                )
            except Exception:
                pass
            time.sleep(0.15)
            l, t, r, b = win32gui.GetWindowRect(hwnd)
            px = max(20, l + 420)
            py = max(20, t + 260)
            pt_hwnd = win32gui.WindowFromPoint((px, py))
            root_hwnd = user32.GetAncestor(pt_hwnd, 2) if pt_hwnd else 0  # GA_ROOT = 2
            if int(root_hwnd) == int(hwnd):
                _send_mouse_abs(px, py, MOUSEEVENTF_MOVE)
                time.sleep(0.05)
                _send_mouse_abs(px, py, MOUSEEVENTF_LEFTDOWN)
                time.sleep(0.03)
                _send_mouse_abs(px, py, MOUSEEVENTF_LEFTUP)
                time.sleep(0.20)

    time.sleep(wait_s)
    return is_window_foreground(hwnd)


def focus_antigravity_window(wait_s: float = 0.15) -> bool:
    """Bring the Antigravity IDE window back to the foreground (e.g., when entering optimization phase)."""
    target_hwnd: Optional[int] = None

    def _cb(hwnd, _):
        nonlocal target_hwnd
        if target_hwnd is not None:
            return False
        if win32gui.IsWindowVisible(hwnd):
            title = win32gui.GetWindowText(hwnd) or ""
            if "antigravity" in title.lower():
                target_hwnd = hwnd
                return False
        return True

    try:
        win32gui.EnumWindows(_cb, None)
    except Exception:
        pass
    if target_hwnd is None:
        return False
    return bring_to_foreground(target_hwnd, wait_s=wait_s)


def capture_screen_bgr() -> np.ndarray:
    """Capture the primary screen as a BGR numpy array (1:1 physical pixels)."""
    im = ImageGrab.grab()
    arr = np.array(im)  # RGB
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def capture_window_bgr(hwnd: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    Non-intrusive window capture using PrintWindow (PW_RENDERFULLCONTENT=2).
    Returns (bgr_image, (win_left, win_top)).
    """
    l, t, r, b = win32gui.GetWindowRect(hwnd)
    w, h = r - l, b - t
    hwndDC = win32gui.GetWindowDC(hwnd)
    mfcDC = win32ui.CreateDCFromHandle(hwndDC)
    saveDC = mfcDC.CreateCompatibleDC()
    saveBitMap = win32ui.CreateBitmap()
    saveBitMap.CreateCompatibleBitmap(mfcDC, w, h)
    saveDC.SelectObject(saveBitMap)
    res = user32.PrintWindow(hwnd, saveDC.GetSafeHdc(), 2)
    bmpinfo = saveBitMap.GetInfo()
    bmpstr = saveBitMap.GetBitmapBits(True)
    im = Image.frombuffer(
        "RGB", (bmpinfo["bmWidth"], bmpinfo["bmHeight"]), bmpstr, "raw", "BGRX", 0, 1
    )
    win32gui.DeleteObject(saveBitMap.GetHandle())
    saveDC.DeleteDC()
    mfcDC.DeleteDC()
    win32gui.ReleaseDC(hwnd, hwndDC)
    if res != 1:
        raise RuntimeError(f"PrintWindow failed (res={res})")
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR), (l, t)


def _send_mouse_abs(x: int, y: int, flags: int) -> None:
    sw, sh = get_screen_size()
    # Map pixel [0..sw-1] to [0..65535]
    ax = int(round(max(0, min(sw - 1, x)) * 65535.0 / max(1, sw - 1)))
    ay = int(round(max(0, min(sh - 1, y)) * 65535.0 / max(1, sh - 1)))
    extra = ctypes.c_ulong(0)
    mi = MOUSEINPUT(
        dx=ax,
        dy=ay,
        mouseData=0,
        dwFlags=flags | MOUSEEVENTF_ABSOLUTE,
        time=0,
        dwExtraInfo=ctypes.pointer(extra),
    )
    inp = INPUT(type=INPUT_MOUSE, union=INPUT_UNION(mi=mi))
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))


def move_mouse_smooth(target_x: int, target_y: int, hwnd: int, duration: float = 0.08, steps: int = 5) -> None:
    """Smoothly move mouse to (target_x, target_y) with emergency-stop/pause & foreground checks."""
    sx, sy = get_cursor_pos()
    for i in range(1, steps + 1):
        check_guard(hwnd, "Edge 窗口失去焦点（已自动暂停）")
        frac = i / steps
        nx = int(round(sx + (target_x - sx) * frac))
        ny = int(round(sy + (target_y - sy) * frac))
        _send_mouse_abs(nx, ny, MOUSEEVENTF_MOVE)
        time.sleep(duration / steps)


def click_drop(
    target_x: int, target_y: int, hwnd: int, aim_pause: float = 0.11, turbo: bool = False
) -> None:
    """
    Move cursor smoothly to (target_x, target_y), pause briefly so the web canvas
    updates the hovering firework's X position, then click to drop.
    When turbo=True (2.0s danger-line emergency rescue), trims motion/hover delays
    to ~90ms total while keeping full failsafe & foreground guards intact.
    """
    if turbo:
        move_mouse_smooth(target_x, target_y, hwnd, duration=0.022, steps=2)
        eff_pause = min(aim_pause, 0.040)
    else:
        move_mouse_smooth(target_x, target_y, hwnd, duration=0.07, steps=5)
        eff_pause = aim_pause

    # Extra small hover wait so canvas definitely receives pointermove and renders top orb at target_x
    t_end = time.perf_counter() + eff_pause
    while time.perf_counter() < t_end:
        check_guard(hwnd, "落子前窗口切换（已自动暂停）")
        time.sleep(0.015 if turbo else 0.02)

    # Final guard check immediately before sending click
    check_guard(hwnd, "落子前窗口切换（已自动暂停）")

    # Re-assert exact position & click
    _send_mouse_abs(target_x, target_y, MOUSEEVENTF_MOVE)
    time.sleep(0.010 if turbo else 0.015)
    _send_mouse_abs(target_x, target_y, MOUSEEVENTF_LEFTDOWN)
    time.sleep(0.028 if turbo else 0.035)
    _send_mouse_abs(target_x, target_y, MOUSEEVENTF_LEFTUP)
