"""
Main runner for 造梦无双 烟花大合成 full-auto AI bot (v22 Proven Double-Lv10 Core + Wider 3-Step Expectimax + Smart Early-Restart + HUD).
Usage:
  python bot.py --dry-run --background                        # Non-intrusive dry-run test
  python bot.py --auto-restart --stop-on-double-lv10          # Hunt Double-Lv10 Vanish
  python bot.py --auto-restart --target-score 10000           # Auto-loop games until score >= 10000
"""

from __future__ import annotations

import argparse
from collections import deque
import os
import sys
import time
from typing import List, Optional

import cv2
import numpy as np

import ai
import controller
import hud
import vision


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RADII_CACHE = os.path.join(BASE_DIR, "calibrated_radii.json")
EMPTY_REF = os.path.join(BASE_DIR, "empty_box_ref.png")
LOGS_DIR = os.path.join(BASE_DIR, "logs")


def sleep_checked(seconds: float, hwnd: Optional[int] = None) -> None:
    """Sleep in small chunks while checking emergency stop / pause & Edge focus."""
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        controller.check_guard(hwnd, "Edge 窗口切至后台（已自动暂停）")
        time.sleep(0.04)


def wait_for_settle_and_next_orb(
    layout: vision.GameLayout,
    hwnd: int,
    status_hud: Optional[hud.StatusHUD] = None,
    min_wait: float = 0.65,
    max_wait: float = 4.2,
    danger_probe_start: float = 0.34,
    prev_was_rescue: bool = False,
) -> tuple[np.ndarray, Optional[vision.Orb], bool]:
    """
    Wait after dropping until:
    A) EXACT 2.0s COUNTDOWN RESCUE INTERRUPT: the game engine's brown pill switches from
       '警戒线' to '警戒 X.X秒' (detected in <0.1ms with 0.0% false positives!):
       - Drop #1 (prev_was_rescue=False): waits until upper danger-zone motion settles (<2%) OR
         elapsed >= 0.56s (avoids mid-air falling-orb false alarms while still firing Drop #1 at ~0.70s!).
       - Drop #2 (prev_was_rescue=True): ZERO motion wait — fires the INSTANT `top` respawns (~0.45s),
         completing a full 2-Drop Turbo Combo (e.g. park Lv4 + chain Lv5) in ~1.25s << 2.00s!
    B) NORMAL MODE: physics motion inside the play box has stabilized for 2 consecutive samples
       after `min_wait`, AND a new hovering top orb is visible.
    Returns (frame_bgr, top_orb, emergency_rescue).
    """
    if status_hud:
        status_hud.update(phase_kind="wait", phase="等待烟花下落与滚稳...")
    t_drop = time.perf_counter()
    sleep_checked(0.36 if prev_was_rescue else danger_probe_start, hwnd=hwnd)

    x1, y1, x2, y2 = layout.x1, layout.y1, layout.x2, layout.y2
    sy = max(y1 + 20, layout.danger_y - 25)

    prev_roi = None
    prev_top_roi = None
    stable_ticks = 0
    danger_streak = 0
    t_start = time.perf_counter()
    top_strip_y2 = min(y2, layout.danger_y + 190)

    while time.perf_counter() - t_start < max_wait:
        controller.check_guard(hwnd, "等待滚稳时窗口切出（已自动暂停）")

        frame = controller.capture_screen_bgr()
        if find_play_again_button(frame) is not None:
            return frame, None, False

        # Exact (<0.1ms) game-engine 2.0s countdown detector ('警戒 X.X秒')!
        countdown_on = vision.check_danger_countdown_active(frame, layout)
        if countdown_on:
            danger_streak += 1
            if status_hud:
                status_hud.update(
                    phase_kind="rescue",
                    phase=(
                        "🚨 2连投绝杀第 2 球极速抢救中！"
                        if prev_was_rescue
                        else "🚨 警戒线倒计时已触发！2 秒极速抢救中..."
                    ),
                )
            top = vision.detect_top_orb(frame, layout, update_radius=False)
            if prev_was_rescue:
                # Already mid-rescue (Drop #2 of a 2-Drop Turbo Combo!): fire IMMEDIATELY once top spawns!
                if top is not None:
                    return frame, top, True
                sleep_checked(0.035, hwnd=hwnd)
                continue

            top_roi_now = cv2.resize(
                frame[layout.danger_y - 20:top_strip_y2, x1:x2], (160, 64), interpolation=cv2.INTER_AREA
            )
            top_still = False
            if prev_top_roi is not None:
                tdiff = np.abs(top_roi_now.astype(np.int16) - prev_top_roi.astype(np.int16)).max(axis=2)
                top_still = float((tdiff > 22).mean()) < 0.020
            prev_top_roi = top_roi_now

            elapsed_cd = time.perf_counter() - t_drop
            if top is not None and danger_streak >= 2 and (top_still or elapsed_cd >= 0.56):
                return frame, top, True
            sleep_checked(0.045, hwnd=hwnd)
            continue
        else:
            danger_streak = 0
            prev_top_roi = None

        elapsed = time.perf_counter() - t_drop
        if elapsed < min_wait:
            sleep_checked(min(0.07, min_wait - elapsed), hwnd=hwnd)
            continue

        roi = cv2.resize(frame[sy:y2, x1:x2], (240, 260), interpolation=cv2.INTER_AREA)

        if prev_roi is not None:
            diff = np.abs(roi.astype(np.int16) - prev_roi.astype(np.int16)).max(axis=2)
            changed_frac = float((diff > 20).mean())
            mean_diff = float(diff.mean())
            if changed_frac < 0.0045 and mean_diff < 2.2:
                stable_ticks += 1
            else:
                stable_ticks = 0
                if status_hud and changed_frac > 0.02:
                    status_hud.update(phase_kind="wait", phase="检测到滚动 / 合成特效，等待静止...")
        prev_roi = roi

        if stable_ticks >= 2:
            top = vision.detect_top_orb(frame, layout, update_radius=True)
            if top is not None:
                return frame, top, vision.check_danger_countdown_active(frame, layout)

        sleep_checked(0.16, hwnd=hwnd)

    frame = controller.capture_screen_bgr()
    top = vision.detect_top_orb(frame, layout, update_radius=True)
    emerg = bool(top is not None and vision.check_danger_countdown_active(frame, layout))
    return frame, top, emerg


def describe_strategy(
    dec: ai.MoveDecision,
    layout: vision.GameLayout,
    orbs: List[vision.Orb],
    in_rescue: bool = False,
) -> str:
    """Concise human-readable Chinese explanation of the AI's move."""
    if in_rescue:
        tier = getattr(dec, "rescue_tier", 1)
        if 10 in dec.expected_merges:
            return "🚨 2秒极限抢救：触发双 10 级烟花消除清场！"
        if tier >= 4:
            return "🚨 2秒极限抢救【1球清线】：精准连消拉回安全区！"
        if tier == 3:
            return "🚨 2秒极限抢救【撞击击落】：侧面撞落越线烟花！"
        if tier == 2:
            return "🚨 2秒极限抢救【2连投组合】：极速铺垫 + 下一球清线！"
        return "🚨 2秒极限抢救【极限降高】：避开危险尖峰全力续命！"
    if dec.expected_merges:
        if 10 in dec.expected_merges:
            return "策略：触发双 10 级烟花消除！大幅加分并清空半场空间"
        if len(dec.expected_merges) >= 2:
            chain = " → ".join(f"Lv{m}→Lv{m+1}" for m in dec.expected_merges[:4])
            return f"策略：预计触发 {len(dec.expected_merges)} 连消！({chain})"
        m = dec.expected_merges[0]
        return f"策略：精准投放到同级烟花，预计合成 Lv{m} → Lv{m+1}"

    rel_x = dec.drop_x_local / max(1.0, float(layout.box_w))
    pos_txt = "靠左" if rel_x < 0.35 else ("靠右" if rel_x > 0.65 else "居中")
    top_y = min((o.y - o.r for o in orbs), default=layout.y2)
    if top_y < layout.danger_y + 180:
        return f"策略：警戒线附近优先保命控高（{pos_txt}低位稳放）"
    return f"策略：{pos_txt}阶梯摆放，保持底板纯净、大球左靠连消"


def find_play_again_button(frame_bgr: np.ndarray) -> Optional[tuple[int, int]]:
    """Return center (x, y) of the orange '再来一局' button on the settlement popup, or None."""
    H, W = frame_bgr.shape[:2]
    # Guard: settlement popup ALWAYS covers center of screen with a bright warm-beige card (~93% beige vs <=6% live)!
    # Prevents orange/gold Lv3/Lv5 orbs inside the dark play box from EVER false-matching '再来一局'!
    card_roi = frame_bgr[int(H * 0.35):int(H * 0.50), int(W * 0.42):int(W * 0.58)]
    beige_frac = float(
        ((card_roi[:, :, 2] > 185) & (card_roi[:, :, 1] > 165) & (card_roi[:, :, 0] > 130)).mean()
    )
    if beige_frac < 0.50:
        return None

    x0, y0, x1, y1 = int(W * 0.48), int(H * 0.68), int(W * 0.72), int(H * 0.84)
    roi = frame_bgr[y0:y1, x0:x1]
    mask = (
        (roi[:, :, 2] > 175) & (roi[:, :, 1] > 100) &
        (roi[:, :, 1] < 185) & (roi[:, :, 0] < 100)
    ).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(cnt)
    area = cv2.contourArea(cnt)
    fill_ratio = area / max(1.0, float(bw * bh))
    area_s = (W * H) / (2560.0 * 1600.0)
    if area > max(3500.0, 12000.0 * area_s) and fill_ratio >= 0.74 and 2.3 <= bw / max(1, bh) <= 5.2:
        return x0 + bx + bw // 2, y0 + by + bh // 2
    return None


def try_click_play_again(frame_bgr: np.ndarray, hwnd: int) -> bool:
    pos = find_play_again_button(frame_bgr)
    if pos is None:
        return False
    cx, cy = pos
    print(f"[INFO] Clicking '再来一局' button at ({cx}, {cy})...", flush=True)
    controller.click_drop(cx, cy, hwnd, aim_pause=0.10)
    sleep_checked(1.2, hwnd=hwnd)
    return True


def find_left_restart_button(frame_bgr: np.ndarray, layout: vision.GameLayout) -> Optional[tuple[int, int]]:
    """Return center (x, y) of the left-panel orange '重新开始' button, or None."""
    H, W = frame_bgr.shape[:2]
    x0 = max(10, int(W * 0.06))
    x1 = max(x0 + 80, layout.x1 - 35)
    y0 = int(H * 0.42)
    y1 = int(H * 0.80)
    roi = frame_bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = (
        (hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 24) &
        (hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 160)
    ).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    num, _, stats, cent = cv2.connectedComponentsWithStats(mask)
    boxes = []
    w_s = W / 2560.0
    h_s = H / 1600.0
    min_bw = max(110, int(round(200.0 * w_s)))
    min_bh = max(24, int(round(36.0 * h_s)))
    min_area = max(3200, int(round(9000.0 * w_s * h_s)))
    for i in range(1, num):
        bx, by, bw, bh, area = stats[i]
        if bw > min_bw and bh > min_bh and area > min_area and 2.3 <= bw / max(1, bh) <= 6.8:
            boxes.append((y0 + by, int(x0 + cent[i][0]), int(y0 + cent[i][1])))
    boxes.sort(key=lambda t: t[0])
    if len(boxes) >= 3:
        return boxes[1][1], boxes[1][2]
    for _, cx, cy in boxes:
        if 0.56 * H <= cy <= 0.67 * H:
            return cx, cy
    return None


def find_modal_confirm_button(frame_bgr: np.ndarray) -> Optional[tuple[int, int]]:
    """Find an orange/green confirm button on a centered dialog popup (e.g. '确定' / '再来一局')."""
    pos = find_play_again_button(frame_bgr)
    if pos is not None:
        return pos
    H, W = frame_bgr.shape[:2]
    x0, y0, x1, y1 = int(W * 0.48), int(H * 0.48), int(W * 0.72), int(H * 0.84)
    roi = frame_bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    orange = (hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 26) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 150)
    green = (hsv[:, :, 0] >= 42) & (hsv[:, :, 0] <= 86) & (hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 110)
    mask = (orange | green).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(cnt)
    area = cv2.contourArea(cnt)
    area_s = (W * H) / (2560.0 * 1600.0)
    if area > max(2400.0, 8000.0 * area_s) and 1.8 <= bw / max(1, bh) <= 5.5:
        return x0 + bx + bw // 2, y0 + by + bh // 2
    return None


def evaluate_bad_opening(
    orbs: List[vision.Orb],
    layout: vision.GameLayout,
    move_idx: int,
    live_score: int,
    highest_lv: int,
    game_vanishes: int,
) -> Optional[str]:
    """
    Detect genuinely poisoned early openings (ONLY when score < 1450 & 0 vanishes!)
    so 10K marathon runs don't waste 10+ minutes grinding out a doomed opening.
    """
    if game_vanishes > 0 or live_score >= 1450 or move_idx < 28:
        return None
    n = len(orbs)
    if n == 0:
        return None
    W = float(layout.box_w)
    H = float(layout.box_h)
    top_y_local = min(o.y - o.r for o in orbs) - layout.y1
    danger_y_local = float(layout.danger_y - layout.y1)

    if live_score < 500 and highest_lv <= 7 and n >= 15:
        return f"前期淤塞 (M{move_idx}, {n}球最高Lv{highest_lv}, {live_score}分)"
    if move_idx >= 45 and live_score < 850 and highest_lv <= 8 and n >= 18:
        return f"Lv8期严重淤塞 (M{move_idx}, {n}球, {live_score}分)"
    if live_score < 1100 and highest_lv <= 8 and n >= 16 and top_y_local < danger_y_local + 170.0:
        return f"前期逼近警戒线 (M{move_idx}, {n}球, {live_score}分)"
    if move_idx >= 70 and live_score < 1200 and highest_lv <= 9 and n >= 18 and top_y_local < danger_y_local + 220.0:
        return f"Lv9期高压淤塞 (M{move_idx}, {n}球, {live_score}分)"

    # Poisoned dead-center first Lv9/Lv10 with floor junk pinned on BOTH walls
    tens = [o for o in orbs if o.level == 10]
    nines = [o for o in orbs if o.level == 9]
    if not tens and len(nines) == 1 and live_score < 1050 and n >= 13:
        k9 = nines[0]
        kx = k9.x - layout.x1
        if 0.43 * W <= kx <= 0.57 * W:
            left_floor = sum(
                1 for o in orbs
                if o.level <= 7 and (o.y + o.r - layout.y1) >= H - 30.0 and (o.x - layout.x1) < kx - k9.r * 0.5
            )
            right_floor = sum(
                1 for o in orbs
                if o.level <= 7 and (o.y + o.r - layout.y1) >= H - 30.0 and (o.x - layout.x1) > kx + k9.r * 0.5
            )
            if left_floor >= 1 and right_floor >= 1 and (left_floor + right_floor) >= 3:
                return f"居中Lv9双侧底板锁死 (x={kx/W:.2f}W, 底球L{left_floor}+R{right_floor})"
    if len(tens) == 1 and not nines and live_score < 1150:
        t = tens[0]
        tx = t.x - layout.x1
        if 0.42 * W <= tx <= 0.58 * W:
            left_floor = sum(
                1 for o in orbs
                if o.level <= 4 and (o.y + o.r - layout.y1) >= H - 30.0 and (o.x - layout.x1) < tx - t.r * 0.5
            )
            right_floor = sum(
                1 for o in orbs
                if o.level <= 4 and (o.y + o.r - layout.y1) >= H - 30.0 and (o.x - layout.x1) > tx + t.r * 0.5
            )
            if left_floor >= 1 and right_floor >= 1 and (left_floor + right_floor) >= 3:
                return f"居中Lv10双侧底板锁死 (x={tx/W:.2f}W, 底废球L{left_floor}+R{right_floor})"
    return None


def trigger_left_restart(frame_bgr: np.ndarray, layout: vision.GameLayout, hwnd: int) -> bool:
    """Click left-panel '重新开始' and confirm any popup / settlement screen to start a fresh board."""
    btn = find_left_restart_button(frame_bgr, layout)
    if btn is None:
        return False
    cx, cy = btn
    print(f"[SMART-RESTART] Clicking left-panel '重新开始' at ({cx}, {cy})...", flush=True)
    controller.click_drop(cx, cy, hwnd, aim_pause=0.10)
    sleep_checked(1.0, hwnd=hwnd)

    for step in range(4):
        f_chk = controller.capture_screen_bgr()
        if step == 0:
            vision.imwrite_unicode(os.path.join(LOGS_DIR, "debug_after_restart_click.png"), f_chk)
        if try_click_play_again(f_chk, hwnd):
            return True
        sc = vision.read_live_score(f_chk, layout)
        top = vision.detect_top_orb(f_chk, layout, update_radius=False)
        if sc == 0 and top is not None:
            orbs_chk = vision.detect_board_orbs(f_chk, layout, top_orb=top, update_radii=False)
            if len(orbs_chk) <= 1:
                print("[SMART-RESTART] Board reset directly to 0!", flush=True)
                return True
        c_btn = find_modal_confirm_button(f_chk)
        if c_btn is not None:
            print(f"[SMART-RESTART] Clicking modal button at {c_btn}...", flush=True)
            controller.click_drop(c_btn[0], c_btn[1], hwnd, aim_pause=0.10)
            sleep_checked(1.1, hwnd=hwnd)
        else:
            sleep_checked(0.5, hwnd=hwnd)
    return False


def run_bot(
    dry_run: bool = False,
    background: bool = False,
    max_moves: int = 0,
    save_frames: bool = False,
    save_every: int = 25,
    countdown: float = 1.0,
    use_hud: bool = True,
    auto_restart: bool = False,
    target_score: int = 0,
    max_games: int = 1,
    stop_on_double_lv10: bool = False,
    min_vanishes: int = 1,
    smart_restart: bool = False,
) -> None:
    os.makedirs(LOGS_DIR, exist_ok=True)

    hwnd = controller.find_edge_game_window()
    if hwnd is None:
        print("[ERROR] Could not find Edge window with 造梦无双 / 4399.")
        sys.exit(1)
    print(f"[INFO] Found Edge game window HWND={hwnd}", flush=True)

    if dry_run and background:
        frame, (wl, wt) = controller.capture_window_bgr(hwnd)
        offset_x = wl
    else:
        print("[INFO] Bringing Edge to foreground...", flush=True)
        ok = controller.bring_to_foreground(hwnd, wait_s=0.45)
        if not ok and not dry_run:
            print("[WAIT] Waiting for Edge game window to become foreground (please click Edge once)...", flush=True)
            t_wait = time.perf_counter()
            while time.perf_counter() - t_wait < 60.0:
                if controller.check_emergency_stop():
                    print("[STOPPED] Emergency stop while waiting for Edge focus.", flush=True)
                    sys.exit(0)
                if controller.is_window_foreground(hwnd):
                    ok = True
                    time.sleep(0.35)
                    break
                time.sleep(0.20)
        if not ok:
            print("[WARN] Could not verify Edge is foreground; please click Edge window.", flush=True)
            if not dry_run:
                sys.exit(1)
        frame = controller.capture_screen_bgr()
        if (auto_restart or target_score > 0) and not dry_run:
            if try_click_play_again(frame, hwnd):
                frame = controller.capture_screen_bgr()
        offset_x = 0

    layout = vision.calibrate_layout(frame, radii_cache_path=RADII_CACHE, empty_ref_path=EMPTY_REF)
    print(
        f"[INFO] Calibrated play box: ({layout.x1},{layout.y1})->({layout.x2},{layout.y2}) "
        f"({layout.box_w}x{layout.box_h}), danger_y={layout.danger_y}, digits={len(layout.digit_templates)}",
        flush=True,
    )

    if dry_run:
        top = vision.detect_top_orb(frame, layout, update_radius=True)
        nxt = vision.detect_next_orb(frame, layout)
        orbs = vision.detect_board_orbs(frame, layout, top_orb=top, update_radii=True)
        live_sc = vision.read_live_score(frame, layout)
        sim_orbs = [ai.SimOrb(o.x - layout.x1, o.y - layout.y1, o.r, o.level) for o in orbs]
        rec_x = None
        if top is not None:
            dec = ai.choose_best_move(
                sim_orbs,
                curr_level=top.level,
                next_level=nxt[0] if nxt else None,
                W=float(layout.box_w),
                H=float(layout.box_h),
                danger_y_local=float(layout.danger_y - layout.y1),
                radii=layout.radii,
                box_x1=float(layout.x1),
                spawn_y_local=float(layout.spawn_y - layout.y1),
            )
            rec_x = dec.drop_x_screen
            print(
                f"[DRY-RUN] Score={live_sc} Top=Lv{top.level} Next=Lv{nxt[0] if nxt else '?'} "
                f"Board={len(orbs)} -> DropX={rec_x + offset_x:.0f} (merges={dec.expected_merges})",
                flush=True,
            )
        vis = vision.draw_debug_overlay(frame, layout, orbs, top, nxt, recommended_x=rec_x)
        cv2.imwrite(os.path.join(BASE_DIR, "debug_dry_run.png"), vis)
        vision.save_radii_cache(layout, RADII_CACHE)
        return

    # Loop configuration: if target_score > 0 and max_games == 1, default to unlimited auto-loop (max_games=0)
    continuous_mode = target_score > 0 or max_games != 1 or stop_on_double_lv10

    # Launch floating non-focus-stealing status HUD once across all looped games!
    status_hud: Optional[hud.StatusHUD] = None
    if use_hud:
        hud_w = max(540, min(755, layout.x1 - 55))
        status_hud = hud.StatusHUD(x=32, y=116, width=hud_w, height=204)
        controller.bring_to_foreground(hwnd, wait_s=0.20)
        if stop_on_double_lv10:
            goal_txt = (
                f"目标：单局触发 ≥{min_vanishes} 次双 Lv10 消除！"
                if min_vanishes >= 2
                else "目标：单局合成双 Lv10 消除！"
            )
        elif target_score > 0:
            goal_txt = f"连打目标 ≥ {target_score} 分"
        else:
            goal_txt = "单局冲高分"
        status_hud.update(
            phase_kind="init",
            stats=f"第 1 局  |  {goal_txt}",
            phase=f"已校准画面与实时读分，{countdown:.1f} 秒后开始自动运行...",
            detail=f"玩法区: {layout.box_w}x{layout.box_h}  |  已精确校准 {len(layout.known_exact_levels)}/10 级半径",
        )

    # Warm up Numba JIT Vision (9x faster) + AI (v35 4-Ply + v36 2s Emergency Rescue) caches
    t_jit = time.perf_counter()
    v_jit_ok = vision.warmup_vision_jit() if hasattr(vision, "warmup_vision_jit") else False
    a_jit_ok = ai.warmup_jit(layout.radii) if hasattr(ai, "warmup_jit") else False
    if v_jit_ok or a_jit_ok:
        print(
            f"[INFO] v36 Numba JIT Vision({v_jit_ok}) + AI/Rescue({a_jit_ok}) ready in {(time.perf_counter() - t_jit):.2f}s",
            flush=True,
        )

    print(
        f"[INFO] v52 R23 DUAL-HEAD NEURAL BELLMAN EXPECTIMAX ({'GM-NN ACTIVE' if getattr(ai, 'HAS_GM_NN', False) else 'v45.2 FALLBACK'}) + 1-HOP LIVE BOX2D (pm=2) + 2s RESCUE STARTED! "
        f"target_score={target_score}, max_games={max_games}, "
        f"stop_on_double_lv10={stop_on_double_lv10} (min_vanishes={min_vanishes}), smart_restart={smart_restart} "
        f"(Stop anytime: ESC / F8 / top-left corner / switch window)",
        flush=True,
    )
    if countdown > 0:
        sleep_checked(countdown, hwnd=hwnd)

    click_y = int(layout.y1 + layout.box_h * 0.36)
    prev_known_count = len(layout.known_exact_levels)
    session_best_score = 0
    session_best_lv = 0
    total_double_lv10_vanishes = 0
    session_rescue_attempts = 0
    session_rescue_saves = 0
    early_restart_count = 0
    game_num = 0
    stop_reason = "任务完成"

    try:
        while max_games == 0 or game_num < max_games:
            game_num += 1
            move_idx = 0
            no_top_streak = 0
            highest_lv_seen = 0
            last_live_score = 0
            prev_move_score = 0
            lv10_present_streak = 0
            prev_lv10_count = 0
            prev_expected_merges: List[int] = []
            game_vanishes = 0
            game_rescue_attempts = 0
            game_rescue_saves = 0
            prev_was_rescue = False
            prev_rescue_turbo_combo = False
            prev_rescue_sig = None
            prev_rescue_drop_x = -1
            game_reached_target = False
            bad_opening_streak = 0
            early_restarted = False
            next_milestone = 4000
            recent_frames: deque = deque(maxlen=6)

            print(
                f"\n[GAME #{game_num}] ===== Starting Game #{game_num} (Session Best: {session_best_score}, Target: {target_score}) =====",
                flush=True,
            )

            while max_moves == 0 or move_idx < max_moves:
                reason = controller.check_emergency_stop()
                if reason:
                    raise InterruptedError(reason)
                if not controller.is_window_foreground(hwnd):
                    raise InterruptedError("Edge 窗口失去焦点（已安全暂停）")

                if move_idx == 0:
                    if status_hud:
                        status_hud.update(
                            phase_kind="vision",
                            stats=f"第 {game_num} 局 · 第 1 步  |  最佳 {session_best_score} / 目标 {target_score or '冲分'}",
                            phase="正在读取新开局画面...",
                        )
                    frame = controller.capture_screen_bgr()
                    top = vision.detect_top_orb(frame, layout, update_radius=True)
                    emergency_rescue = False
                else:
                    frame, top, emergency_rescue = wait_for_settle_and_next_orb(
                        layout, hwnd, status_hud=status_hud, prev_was_rescue=prev_rescue_turbo_combo
                    )

                # Read live score from left 积分 panel whenever board is active!
                live_sc = vision.read_live_score(frame, layout)
                if live_sc is not None and (live_sc >= last_live_score or move_idx <= 2):
                    # Guard against single-frame OCR glitch jumping > 2000 in 1 move
                    if move_idx <= 2 or live_sc - last_live_score <= 1500:
                        last_live_score = live_sc
                        if last_live_score > session_best_score:
                            session_best_score = last_live_score

                # Save trophy snapshot on major high-score milestones (4000, 5000, ..., 9000)
                if last_live_score >= next_milestone:
                    print(f"\n[MILESTONE] 🚀 Game #{game_num} crossed {last_live_score} pts at Move {move_idx}!", flush=True)
                    cv2.imwrite(
                        os.path.join(LOGS_DIR, f"MILESTONE_g{game_num:02d}_m{move_idx:04d}_s{last_live_score}.png"),
                        frame,
                    )
                    while next_milestone <= last_live_score:
                        next_milestone += 1000

                # Check if we ALREADY hit the target score mid-game!
                if target_score > 0 and last_live_score >= target_score:
                    game_reached_target = True
                    stop_reason = f"恭喜达标！第 {game_num} 局实测达到 {last_live_score} 分（已超过 {target_score} 目标）！"
                    print(f"\n[VICTORY] {stop_reason}", flush=True)
                    cv2.imwrite(
                        os.path.join(LOGS_DIR, f"VICTORY_g{game_num:02d}_score_{last_live_score}.png"),
                        frame,
                    )
                    break

                if top is None:
                    no_top_streak += 1
                    # Also check immediately if '再来一局' popup already appeared!
                    popup_btn = find_play_again_button(frame)
                    if status_hud:
                        status_hud.update(
                            phase_kind="wait",
                            phase=f"第 {game_num} 局检测结算状态中（{no_top_streak}/3）...",
                        )
                    if popup_btn is not None or no_top_streak >= 3:
                        pop_sc = vision.read_popup_score(frame, layout)
                        if pop_sc is not None and pop_sc >= last_live_score and pop_sc - last_live_score <= 1500:
                            last_live_score = pop_sc
                            if last_live_score > session_best_score:
                                session_best_score = last_live_score
                        print(
                            f"[GAME #{game_num} DONE] Moves={move_idx}, Score={last_live_score}, "
                            f"Peak=Lv{highest_lv_seen}, DoubleLv10Vanishes={game_vanishes}, "
                            f"RescueSaves={game_rescue_saves}/{game_rescue_attempts}, SessionBest={session_best_score}",
                            flush=True,
                        )
                        cv2.imwrite(
                            os.path.join(LOGS_DIR, f"g{game_num:02d}_end_s{last_live_score}_lv{highest_lv_seen}_v{game_vanishes}.png"),
                            frame,
                        )
                        # Dump last 6 moves before Game Over whenever vanish target wasn't met!
                        if game_vanishes < max(1, min_vanishes) and recent_frames:
                            for dm_idx, dfrm, dorbs, dtop, dnxt, ddrop in recent_frames:
                                dvis = vision.draw_debug_overlay(dfrm, layout, dorbs, dtop, dnxt, recommended_x=ddrop)
                                cv2.imwrite(os.path.join(LOGS_DIR, f"g{game_num:02d}_death_m{dm_idx:04d}.png"), dvis)
                        if target_score > 0 and last_live_score >= target_score:
                            game_reached_target = True
                            stop_reason = f"恭喜达标！第 {game_num} 局结算达到 {last_live_score} 分（超过 {target_score} 目标）！"
                            print(f"\n[VICTORY] {stop_reason}", flush=True)
                        elif stop_on_double_lv10 and game_vanishes >= max(1, min_vanishes):
                            game_reached_target = True
                            stop_reason = f"大捷！第 {game_num} 局成功触发 {game_vanishes} 次双 10 级烟花消除，最终 {last_live_score} 分！"
                            print(f"\n[VICTORY_DOUBLE_LV10] {stop_reason}", flush=True)
                        break
                    sleep_checked(0.75, hwnd=hwnd)
                    continue
                no_top_streak = 0

                if status_hud:
                    status_hud.update(
                        phase_kind="vision",
                        phase="正在识别场内烟花坐标与等级...",
                    )

                nxt = vision.detect_next_orb(frame, layout)
                next_lv = nxt[0] if nxt is not None else None

                t_vis = time.perf_counter()
                orbs = vision.detect_board_orbs(frame, layout, top_orb=top, update_radii=True)
                vis_ms = (time.perf_counter() - t_vis) * 1000.0

                if len(layout.known_exact_levels) != prev_known_count:
                    prev_known_count = len(layout.known_exact_levels)
                    vision.save_radii_cache(layout, RADII_CACHE)
                    print(
                        "[CALIB] Learned exact radii:",
                        {lv: round(layout.radii[lv], 1) for lv in sorted(layout.known_exact_levels)},
                        flush=True,
                    )

                max_lv = max((o.level for o in orbs), default=0)
                highest_lv_seen = max(highest_lv_seen, max_lv, top.level)
                session_best_lv = max(session_best_lv, highest_lv_seen)

                # Evaluate exact game-engine 2.0s countdown ('警戒 X.X秒') & track live Rescue saves!
                min_orb_top = min((o.y - o.r for o in orbs), default=float(layout.y2))
                danger_margin_px = min_orb_top - float(layout.danger_y)
                countdown_live = vision.check_danger_countdown_active(frame, layout)
                # ONLY enter panic rescue when the game's actual 2.0s countdown is ticking OR an orb
                # genuinely crosses ABOVE danger_y (margin <= -3px)! Keep v35 4-Ply in full command on safe +2..+12px boards!
                in_rescue = countdown_live or (danger_margin_px <= -3.0)
                if prev_was_rescue and not in_rescue:
                    game_rescue_saves += 1
                    session_rescue_saves += 1
                    print(
                        f"[RESCUE-SAVED] 🛡️ Game #{game_num} M{move_idx}: 2.0s Countdown CLEARED! "
                        f"(margin={danger_margin_px:+.0f}px, game_saves={game_rescue_saves}/{game_rescue_attempts})",
                        flush=True,
                    )

                # Live Double-Lv10 Vanish Detection!
                curr_lv10_count = sum(1 for o in orbs if o.level == 10)
                score_delta = last_live_score - prev_move_score
                if (
                    lv10_present_streak >= 2
                    and curr_lv10_count < prev_lv10_count
                    and (score_delta >= 50 or 10 in prev_expected_merges)
                ):
                    game_vanishes += 1
                    total_double_lv10_vanishes += 1
                    print(
                        f"\n[DOUBLE_LV10_VANISH] 🎉🎉🎉 CONFIRMED DOUBLE Lv10 VANISH #{game_vanishes} "
                        f"in Game #{game_num} at Move {move_idx} (Score={last_live_score}, +{score_delta})!\n",
                        flush=True,
                    )
                    v_vis = vision.draw_debug_overlay(frame, layout, orbs, top, nxt)
                    cv2.imwrite(
                        os.path.join(LOGS_DIR, f"VICTORY_DOUBLE_LV10_g{game_num:02d}_m{move_idx:04d}_s{last_live_score}.png"),
                        v_vis,
                    )
                if curr_lv10_count > 0:
                    lv10_present_streak += 1
                else:
                    lv10_present_streak = 0
                prev_lv10_count = curr_lv10_count
                prev_move_score = last_live_score

                top_name = hud.LEVEL_NAMES.get(top.level, f"Lv{top.level}")
                nxt_name = hud.LEVEL_NAMES.get(next_lv, "?") if next_lv else "?"
                max_name = hud.LEVEL_NAMES.get(highest_lv_seen, f"Lv{highest_lv_seen}")
                vanish_tag = f" | 双10消除×{game_vanishes}🎉" if game_vanishes > 0 else ""
                stats_str = (
                    f"第{game_num}局·{move_idx+1}步 | 本局 {last_live_score}分 | 最佳 {session_best_score}"
                    + (f"/{target_score}" if target_score > 0 else "")
                    + vanish_tag
                )

                if smart_restart and continuous_mode:
                    bad_reason = evaluate_bad_opening(
                        orbs, layout, move_idx, last_live_score, highest_lv_seen, game_vanishes
                    )
                    if bad_reason is not None:
                        bad_opening_streak += 1
                        if bad_opening_streak >= 2:
                            print(f"[SMART-RESTART] Game #{game_num} aborted early: {bad_reason}", flush=True)
                            if status_hud:
                                status_hud.update(
                                    phase_kind="init",
                                    stats=stats_str,
                                    phase="检测到劣势开局，立即点击“重新开始”刷好盘！",
                                    detail=bad_reason,
                                    strategy="智能劣势开局重开：节省时间全力冲刺 10000 分",
                                )
                            if trigger_left_restart(frame, layout, hwnd):
                                early_restarted = True
                                break
                            bad_opening_streak = 0
                    else:
                        bad_opening_streak = 0

                if status_hud:
                    if in_rescue:
                        status_hud.update(
                            phase_kind="rescue",
                            stats=stats_str,
                            phase=f"🚨 警戒线 2 秒极速抢救推演中（余量 {danger_margin_px:+.0f}px）...",
                            detail=f"当前: {top_name} → 下一个: {nxt_name}  |  场内 {len(orbs)} 球 · 最高 {max_name}",
                        )
                    else:
                        status_hud.update(
                            phase_kind="think",
                            stats=stats_str,
                            phase="v52 R23 800局双头神经 + 零地震实机物理 4层狙击推演中...",
                            detail=f"当前: {top_name} → 下一个: {nxt_name}  |  场内 {len(orbs)} 球 · 最高 {max_name}",
                        )

                # Build AI board state with Resting-State All-Pairs Vision De-Overlap Bridge:
                # Eliminates 1.5-4.5px Vision circle-fit overlap so phys_mode=0 (12,592 Box2D!) NEVER triggers phantom earthquakes!
                W_loc = float(layout.box_w)
                H_loc = float(layout.box_h)
                sim_orbs = [
                    ai.SimOrb(
                        x=max(r_eff, min(W_loc - r_eff, o.x - layout.x1)),
                        y=min(H_loc - r_eff, o.y - layout.y1),
                        r=r_eff,
                        level=o.level,
                    )
                    for o in orbs
                    for r_eff in (min(o.r, layout.radii[o.level]) if o.level in layout.known_exact_levels else o.r,)
                ]
                n_so = len(sim_orbs)
                # Pass 1: Mass-weighted Gauss-Seidel positional de-overlap (keeps resting giants anchored, shifts light jitter!)
                for _it in range(14):
                    moved = False
                    for i in range(n_so):
                        oi = sim_orbs[i]
                        for j in range(i + 1, n_so):
                            oj = sim_orbs[j]
                            dx_p = oj.x - oi.x
                            dy_p = oj.y - oi.y
                            d = float(np.hypot(dx_p, dy_p))
                            # Same-level resting orbs must stay strictly separated above merge thresh (sum_r - 1.5);
                            # Diff-level resting orbs must stay strictly below pm=0 wake thresh (overlap < 1.8px)!
                            target_d = (oi.r + oj.r + 0.35) if oi.level == oj.level else (oi.r + oj.r + 0.15)
                            if d < target_d and d > 1e-3:
                                ov = target_d - d
                                nx_p, ny_p = dx_p / d, dy_p / d
                                wi_m = oi.inv_m
                                wj_m = oj.inv_m
                                # Floor-resting giants stay strongly anchored
                                if oi.y + oi.r >= H_loc - 6.0 and oi.level >= 7:
                                    wi_m *= 0.15
                                if oj.y + oj.r >= H_loc - 6.0 and oj.level >= 7:
                                    wj_m *= 0.15
                                wsum = wi_m + wj_m
                                if wsum > 1e-12:
                                    fi = ov * (wi_m / wsum)
                                    fj = ov * (wj_m / wsum)
                                    oi.x -= nx_p * fi
                                    oi.y -= ny_p * fi
                                    oj.x += nx_p * fj
                                    oj.y += ny_p * fj
                                    moved = True
                    for o in sim_orbs:
                        if o.x < o.r:
                            o.x = o.r
                        elif o.x > W_loc - o.r:
                            o.x = W_loc - o.r
                        if o.y > H_loc - o.r:
                            o.y = H_loc - o.r
                    if not moved:
                        break
                # Pass 2: Safety fallback ONLY for wall-wedged residual overlaps > 0.6px (or any same-level < sum_r - 0.5)
                for i in range(n_so):
                    oi = sim_orbs[i]
                    for j in range(i + 1, n_so):
                        oj = sim_orbs[j]
                        d = float(np.hypot(oj.x - oi.x, oj.y - oi.y))
                        lim_d = (oi.r + oj.r + 0.1) if oi.level == oj.level else (oi.r + oj.r - 0.6)
                        if d < lim_d and d > 4.0:
                            goal = (d - 0.4) if oi.level == oj.level else (d + 0.5)
                            sc_r = max(0.92, min(1.0, goal / max(1.0, oi.r + oj.r)))
                            oi.r *= sc_r
                            oj.r *= sc_r
                            oi.inv_m = 1.0 / max(1.0, oi.r * oi.r)
                            oj.inv_m = 1.0 / max(1.0, oj.r * oj.r)

                top_y_local = float(top.y - layout.y1)
                t_ai = time.perf_counter()
                if in_rescue:
                    game_rescue_attempts += 1
                    session_rescue_attempts += 1
                    dec = ai.choose_rescue_move(
                        sim_orbs,
                        curr_level=top.level,
                        next_level=next_lv,
                        W=float(layout.box_w),
                        H=float(layout.box_h),
                        danger_y_local=float(layout.danger_y - layout.y1),
                        radii=layout.radii,
                        box_x1=float(layout.x1),
                        spawn_y_local=top_y_local,
                    )
                else:
                    dec = ai.choose_best_move(
                        sim_orbs,
                        curr_level=top.level,
                        next_level=next_lv,
                        W=float(layout.box_w),
                        H=float(layout.box_h),
                        danger_y_local=float(layout.danger_y - layout.y1),
                        radii=layout.radii,
                        box_x1=float(layout.x1),
                        spawn_y_local=top_y_local,
                    )
                ai_ms = (time.perf_counter() - t_ai) * 1000.0

                move_idx += 1
                drop_x_int = int(round(dec.drop_x_screen))
                drop_x_int = max(layout.x1 + 25, min(layout.x2 - 25, drop_x_int))
                cur_rescue_sig = (top.level, next_lv, last_live_score, len(orbs))
                if (
                    in_rescue
                    and prev_was_rescue
                    and cur_rescue_sig == prev_rescue_sig
                    and prev_rescue_drop_x > 0
                    and abs(drop_x_int - prev_rescue_drop_x) <= 45
                ):
                    # Previous rescue click was refused/blocked at prev_rescue_drop_x: pick the open side with deepest headroom!
                    r_pad = int(round(layout.radii.get(top.level, 70.0))) + 10
                    cands_open = [
                        layout.x1 + r_pad,
                        layout.x1 + int(layout.box_w * 0.25),
                        layout.x1 + int(layout.box_w * 0.75),
                        layout.x2 - r_pad,
                    ]
                    best_alt_x = drop_x_int
                    best_alt_y = -1e9
                    for cx_alt in cands_open:
                        if abs(cx_alt - prev_rescue_drop_x) < 110:
                            continue
                        col_top = float(layout.y2)
                        for ob in orbs:
                            if abs(ob.x - cx_alt) < ob.r + layout.radii.get(top.level, 60.0) * 0.85:
                                col_top = min(col_top, ob.y - ob.r)
                        if col_top > best_alt_y:
                            best_alt_y = col_top
                            best_alt_x = cx_alt
                    print(
                        f"[RESCUE-UNSTUCK] Prev drop X={prev_rescue_drop_x} blocked; diverting to open X={best_alt_x}!",
                        flush=True,
                    )
                    drop_x_int = max(layout.x1 + 25, min(layout.x2 - 25, int(best_alt_x)))
                strat_txt = describe_strategy(dec, layout, orbs, in_rescue=in_rescue)

                if status_hud:
                    status_hud.update(
                        phase_kind="rescue" if in_rescue else "click",
                        stats=stats_str,
                        phase=(
                            f"🚨 极速抢救投放 {top_name} -> X={drop_x_int}！"
                            if in_rescue
                            else f"瞄准 X={drop_x_int}，投放 {top_name}！"
                        ),
                        detail=f"当前: {top_name} → 下一个: {nxt_name}  |  场内 {len(orbs)} 球 · 最高 {max_name}",
                        strategy=strat_txt,
                        footer=f"识别 {vis_ms:.0f}ms · 推演 {ai_ms:.0f}ms  |  已抢救成功 {game_rescue_saves} 次  |  急停: ESC / F8",
                    )

                rescue_tag = (
                    f" [RESCUE T{dec.rescue_tier} m={danger_margin_px:+.0f}px->pred={dec.predicted_top_y-(layout.danger_y-layout.y1):+.0f}px]"
                    if in_rescue
                    else ""
                )
                print(
                    f"[G{game_num:02d} M{move_idx:03d}] Score={last_live_score:5d} | "
                    f"Top=Lv{top.level} Next=Lv{next_lv} | Board={len(orbs):2d}(peak={highest_lv_seen:2d}) | "
                    f"DropX={drop_x_int} Merges={dec.expected_merges} | vis={vis_ms:.0f}ms ai={ai_ms:.0f}ms{rescue_tag}",
                    flush=True,
                )

                if save_frames and (move_idx == 1 or in_rescue or move_idx % max(1, save_every) == 0):
                    vis = vision.draw_debug_overlay(frame, layout, orbs, top, nxt, recommended_x=drop_x_int)
                    fname = f"g{game_num:02d}_rescue_m{move_idx:04d}.png" if in_rescue else f"g{game_num:02d}_move_{move_idx:04d}.png"
                    cv2.imwrite(os.path.join(LOGS_DIR, fname), vis)

                recent_frames.append((move_idx, frame, orbs, top, nxt, drop_x_int))
                prev_expected_merges = list(dec.expected_merges)
                prev_was_rescue = in_rescue
                prev_rescue_turbo_combo = bool(
                    in_rescue and (not prev_rescue_turbo_combo) and getattr(dec, "rescue_tier", 1) == 2
                )
                prev_rescue_sig = cur_rescue_sig if in_rescue else None
                prev_rescue_drop_x = drop_x_int if in_rescue else -1

                controller.click_drop(
                    drop_x_int,
                    click_y,
                    hwnd,
                    aim_pause=0.050 if in_rescue else 0.11,
                    turbo=in_rescue,
                )

            # End of single game: check if target reached, smart-restarted, or max_games hit
            if early_restarted:
                early_restart_count += 1
                print(
                    f"[GAME #{game_num} EARLY-RESTART #{early_restart_count}] Moves={move_idx}, Score={last_live_score}, "
                    f"Peak=Lv{highest_lv_seen}, SessionBest={session_best_score}",
                    flush=True,
                )
                if early_restart_count <= max(3, max_games):
                    game_num -= 1
                continue
            if game_reached_target:
                break
            if stop_on_double_lv10 and game_vanishes >= max(1, min_vanishes):
                stop_reason = f"大捷！第 {game_num} 局成功触发 {game_vanishes} 次双 10 级烟花消除，最终 {last_live_score} 分！"
                break
            if max_games != 0 and game_num >= max_games:
                stop_reason = f"已完成 {game_num} 局（本次最高 {session_best_score} 分，双10消除 {total_double_lv10_vanishes} 次）"
                break
            if not continuous_mode:
                stop_reason = f"本局结束（得分 {last_live_score}，最高 Lv{highest_lv_seen}）"
                break

            # Continuous Auto-Loop: click '再来一局' and start next game!
            if status_hud:
                retry_reason = (
                    f"未达单局 {min_vanishes} 次双 10 消（本局 {game_vanishes} 次），1.5 秒后开启第 {game_num + 1} 局..."
                    if stop_on_double_lv10
                    else f"未达 {target_score} 分，1.5 秒后自动点击“再来一局”开启第 {game_num + 1} 局..."
                )
                stats_str = (
                    f"第 {game_num} 局结束 ({last_live_score} 分) | 最佳 {session_best_score}"
                    if stop_on_double_lv10
                    else f"第 {game_num} 局结束 ({last_live_score} 分) | 最佳 {session_best_score}/{target_score}"
                )
                status_hud.update(
                    phase_kind="init",
                    stats=stats_str,
                    phase=retry_reason,
                    detail=f"上局战绩：{move_idx} 步 · {last_live_score} 分 · 最高 Lv{highest_lv_seen}",
                    strategy=(
                        "正在无缝连打冲刺双 10 级烟花消除..."
                        if stop_on_double_lv10
                        else f"正在无缝连打冲刺 {target_score} 分纪录..."
                    ),
                )
            sleep_checked(1.5, hwnd=hwnd)

            # Retry finding & clicking '再来一局' up to 5 times
            restarted = False
            for _ in range(5):
                f_chk = controller.capture_screen_bgr()
                if try_click_play_again(f_chk, hwnd):
                    restarted = True
                    break
                sleep_checked(0.6, hwnd=hwnd)
            if not restarted:
                stop_reason = "未能找到“再来一局”按钮，已安全停止"
                print(f"[WARN] {stop_reason}", flush=True)
                break

    except InterruptedError as e:
        stop_reason = str(e)
        print(f"\n[STOPPED] {stop_reason}", flush=True)
    except KeyboardInterrupt:
        stop_reason = "用户按 Ctrl+C 停止"
        print(f"\n[STOPPED] {stop_reason}", flush=True)
    finally:
        vision.save_radii_cache(layout, RADII_CACHE)
        if status_hud:
            status_hud.update(
                phase_kind="done",
                phase=f"已停止：{stop_reason}",
                detail=f"共打 {game_num} 局  |  本次连打最高分 {session_best_score}  |  最高合成 Lv{session_best_lv}",
                strategy="已自动保存校准数据，状态栏 3 秒后关闭",
            )
            time.sleep(3.0)
            status_hud.close()
        print(
            f"[SUMMARY] Games={game_num}, SessionBestScore={session_best_score}, "
            f"PeakLevel=Lv{session_best_lv}, DoubleLv10Vanishes={total_double_lv10_vanishes}, "
            f"RescueSaves={session_rescue_saves}/{session_rescue_attempts}, Reason={stop_reason}",
            flush=True,
        )
        # Automatically switch back to Antigravity window when batch finishes so user sees optimization progress!
        if "失去焦点" not in stop_reason and "lost focus" not in stop_reason.lower():
            if controller.focus_antigravity_window(wait_s=0.15):
                print("[INFO] Switched foreground focus back to Antigravity window.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="造梦无双 烟花大合成 v18 3-Step Expectimax + Unified Twin-King Hydraulic-Jack AI Bot")
    parser.add_argument("--dry-run", action="store_true", help="Detect & decide once without moving mouse")
    parser.add_argument("--background", action="store_true", help="Use PrintWindow capture in dry-run")
    parser.add_argument("--moves", type=int, default=0, help="Max moves per game (0 = until Game Over)")
    parser.add_argument("--save-frames", action="store_true", help="Save annotated debug PNGs to logs/")
    parser.add_argument("--save-every", type=int, default=30, help="Save every Nth move when --save-frames is set")
    parser.add_argument("--countdown", type=float, default=1.0, help="Countdown seconds before first click")
    parser.add_argument("--no-hud", action="store_true", help="Disable floating status HUD")
    parser.add_argument("--auto-restart", action="store_true", help="Auto-click '再来一局' if settlement popup is open")
    parser.add_argument("--target-score", type=int, default=0, help="Loop games until live score reaches target_score")
    parser.add_argument("--max-games", type=int, default=-1, help="Max games to play (0 = unlimited, -1 = auto)")
    parser.add_argument("--stop-on-double-lv10", action="store_true", help="Stop after a game achieves Double-Lv10 Vanish")
    parser.add_argument("--min-vanishes", type=int, default=1, help="Min Double-Lv10 Vanishes in one game required to stop")
    parser.add_argument("--smart-restart", action="store_true", help="Abort genuinely poisoned low-score openings via left '重新开始' button")
    args = parser.parse_args()

    max_games = args.max_games
    if max_games < 0:
        max_games = 0 if (args.target_score > 0 or args.stop_on_double_lv10) else 1

    run_bot(
        dry_run=args.dry_run,
        background=args.background,
        max_moves=args.moves,
        save_frames=args.save_frames,
        save_every=args.save_every,
        countdown=args.countdown,
        use_hud=not args.no_hud,
        auto_restart=args.auto_restart,
        target_score=args.target_score,
        max_games=max_games,
        stop_on_double_lv10=args.stop_on_double_lv10,
        min_vanishes=max(1, args.min_vanishes),
        smart_restart=args.smart_restart,
    )


if __name__ == "__main__":
    main()
