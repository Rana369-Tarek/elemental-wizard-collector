"""مصنّف الإشارات + محرّك التعاويذ (Python).

يعمل فوق نقاط اليد الـ 21 القادمة من MediaPipe، ويحوّل حركات اليد إلى أحداث سحرية
(كرة نار، صاعقة، جليد، ...). كل الإحداثيات هنا بالبكسل داخل "إطار مرجعي" ثابت
(REF_W × REF_H) بعد قلب الصورة كالمرآة، وواجهة اللعبة تقوم بتحجيمها إلى الشاشة.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

Pt = Tuple[float, float]

GUST_SPEED = 1500  # بكسل/ثانية في الإطار المرجعي
QUAKE_SPEED = 1500
SHIELD_HOLD_MS = 1000  # مدة تثبيت الكف المفتوحة قبل ظهور الدرع

POSES = ("fist", "open", "point", "two", "pinch", "thumb", "horns", "shaka", "none")


def _d(a: Pt, b: Pt) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def classify(l: List[Pt]) -> str:
    """يصنّف وضعية اليد من 21 نقطة (إحداثيات بالبكسل المرجعي)."""
    size = _d(l[0], l[9]) or 1e-4

    def ext(tip: int, pip: int) -> bool:
        return _d(l[0], l[tip]) > _d(l[0], l[pip]) * 1.12

    idx, mid, ring, pnk = ext(8, 6), ext(12, 10), ext(16, 14), ext(20, 18)
    thumb_ext = _d(l[4], l[17]) > _d(l[3], l[17]) * 1.08 and _d(l[4], l[5]) > size * 0.55
    pinch_d = _d(l[4], l[8]) / size
    n = sum((idx, mid, ring, pnk))

    if pinch_d < 0.32 and (mid or ring or pnk):
        return "pinch"
    if n == 4:
        return "open"
    if n == 0:
        if thumb_ext and l[4][1] < l[3][1] and l[4][1] < l[5][1] - size * 0.3:
            return "thumb"
        return "fist"
    if idx and pnk and not mid and not ring:
        return "horns"  # 🤘 سهام
    if pnk and thumb_ext and not idx and not mid and not ring:
        return "shaka"  # 🤙 إعصار
    if idx and not mid and not ring and not pnk:
        return "point"
    if idx and mid and not ring and not pnk:
        return "two"
    return "none"


@dataclass
class Hand:
    pts: List[Pt]
    pose: str
    palm: Pt
    tip: Pt
    dir: Pt
    size: float
    stable: str = "none"
    slot: int = 0
    charge: float = 0.0  # تقدّم شحن الدرع 0..1


# مصنّف مدرَّب اختياري (نظام هجين: يُستخدم إذا وُجد وكانت ثقته كافية، وإلا القواعد)
_ML = None


def set_ml(fn) -> None:
    global _ML
    _ML = fn


def make_hand(pts: List[Pt]) -> Hand:
    palm = (
        sum(pts[i][0] for i in (0, 5, 9, 13, 17)) / 5,
        sum(pts[i][1] for i in (0, 5, 9, 13, 17)) / 5,
    )
    dx, dy = pts[9][0] - pts[0][0], pts[9][1] - pts[0][1]
    ln = math.hypot(dx, dy) or 1.0
    pose = classify(pts)
    if _ML is not None:
        pose = _ML(pts, pose)
    return Hand(pts, pose, palm, pts[8], (dx / ln, dy / ln), ln, pose)


@dataclass
class _Slot:
    raw: str = "none"
    raw_count: int = 0
    pose: str = "none"
    since: float = 0
    fist_start: float = 0
    fist_dur: float = 0
    last_fist_at: float = -9999
    last_fire: float = -9999
    last_bolt: float = -9999
    last_hole: float = -9999
    last_heal: float = -9999
    trail: List[Tuple[float, float, float]] = field(default_factory=list)
    not_point_since: float = 0
    last_arrows: float = -9999
    last_gust: float = -9999
    last_tornado: float = -9999
    last_quake: float = -9999
    hist: List[Tuple[float, float, float]] = field(default_factory=list)  # (x, y, t) للكف


class GestureEngine:
    """يحوّل تتابع الأوضاع إلى أحداث تعاويذ (نفس منطق النسخة الأصلية)."""

    def __init__(self, w: float, h: float):
        self.w, self.h = w, h
        self.reset()

    def reset(self):
        self.slots = [_Slot(), _Slot()]
        self.together_at = -9999.0
        self.last_ice = -9999.0
        self.last_circle = -9999.0
        self.last_warp = -1e9
        self.fists_since = 0.0
        self.shields: List[dict] = []

    def trails(self) -> List[List[Tuple[float, float, float]]]:
        return [s.trail for s in self.slots]

    def update(self, hands: List[Hand], now: float) -> List[dict]:
        events: List[dict] = []
        self.shields = []
        hands.sort(key=lambda h: h.palm[0])

        for i, h in enumerate(hands[:2]):
            h.slot = i
            s = self.slots[i]
            # تنعيم الوضعية: إطاران متتاليان
            if h.pose == s.raw:
                s.raw_count += 1
            else:
                s.raw, s.raw_count = h.pose, 1
            if s.raw_count >= 2 and s.pose != h.pose:
                prev = s.pose
                s.pose, s.since = h.pose, now
                if h.pose == "fist":
                    s.fist_start = now
                if prev == "fist":
                    s.fist_dur = now - s.fist_start
                # قبضة ثم فتح اليد => كرة نار
                if h.pose == "open" and now - s.last_fist_at < 750 and s.fist_dur > 100 and now - s.last_fire > 350:
                    s.last_fire = now
                    events.append(_ev("fire", h.palm[0], h.palm[1], h.dir[0], h.dir[1]))
            if s.pose == "fist":
                s.last_fist_at = now
                s.fist_dur = now - s.fist_start
            h.stable = s.pose

            held = now - s.since
            if s.pose == "open":
                h.charge = min(1.0, held / SHIELD_HOLD_MS)
            if s.pose == "open" and held > SHIELD_HOLD_MS:
                self.shields.append({"x": h.palm[0], "y": h.palm[1], "r": h.size * 0.9 + 40})
            if s.pose == "two" and held > 160 and now - s.last_bolt > 520:
                s.last_bolt = now
                events.append(_ev("lightning", h.tip[0], h.tip[1], h.dir[0], h.dir[1]))
            if s.pose == "pinch" and held > 380 and now - s.last_hole > 5200:
                s.last_hole = now
                mx = (h.pts[4][0] + h.pts[8][0]) / 2
                my = (h.pts[4][1] + h.pts[8][1]) / 2
                events.append(_ev("blackhole", mx, my, 0, -1))
            if s.pose == "thumb" and held > 520 and now - s.last_heal > 6500:
                s.last_heal = now
                events.append(_ev("heal", h.palm[0], h.palm[1], 0, -1))
            # سجلّ حركة الكف لحساب السرعة
            s.hist.append((h.palm[0], h.palm[1], now))
            while s.hist and now - s.hist[0][2] > 220:
                s.hist.pop(0)
            vx = vy = 0.0
            if len(s.hist) >= 3:
                dt = (s.hist[-1][2] - s.hist[0][2]) / 1000.0
                if dt > 0.05:
                    vx = (s.hist[-1][0] - s.hist[0][0]) / dt
                    vy = (s.hist[-1][1] - s.hist[0][1]) / dt
            # 🤘 سهام الأرواح
            if s.pose == "horns" and held > 250 and now - s.last_arrows > 1100:
                s.last_arrows = now
                events.append(_ev("arrows", h.palm[0], h.palm[1], h.dir[0], h.dir[1]))
            # 🤙 إعصار الرمال
            if s.pose == "shaka" and held > 300 and now - s.last_tornado > 5000:
                s.last_tornado = now
                events.append(_ev("tornado", h.palm[0], h.palm[1], 0, -1))
            # 💨 هبّة ريح: كف مفتوحة تُسحب أفقياً بسرعة
            if s.pose == "open" and abs(vx) > GUST_SPEED and abs(vx) > abs(vy) * 1.6 and now - s.last_gust > 800:
                s.last_gust = now
                events.append(_ev("gust", h.palm[0], h.palm[1], 1 if vx > 0 else -1, 0))
            # 🌋 زلزال: قبضة تهوي للأسفل بسرعة
            if s.pose == "fist" and vy > QUAKE_SPEED and vy > abs(vx) * 1.4 and now - s.last_quake > 3500:
                s.last_quake = now
                events.append(_ev("quake", h.palm[0], h.palm[1], 0, 1))
            # رسم دائرة بالسبابة => عاصفة نيازك
            if s.pose == "point":
                s.not_point_since = 0
                s.trail.append((h.tip[0], h.tip[1], now))
                while s.trail and now - s.trail[0][2] > 1600:
                    s.trail.pop(0)
                if now - self.last_circle > 1500 and _is_circle(s.trail, self.w, self.h):
                    self.last_circle = now
                    c = _centroid(s.trail)
                    s.trail.clear()
                    events.append(_ev("meteor", c[0], c[1], 0, -1))
            else:
                if not s.not_point_since:
                    s.not_point_since = now
                if now - s.not_point_since > 350:
                    s.trail.clear()

        for i in range(len(hands), len(self.slots)):
            self.slots[i].trail.clear()
            self.slots[i].hist.clear()
            self.slots[i].pose = "none"
            self.slots[i].raw = "none"

        # قبضتان متلاصقتان => إبطاء الزمن
        if len(hands) >= 2 and hands[0].stable == "fist" and hands[1].stable == "fist":
            diag = math.hypot(self.w, self.h)
            if _d(hands[0].palm, hands[1].palm) / diag < 0.22:
                if not self.fists_since:
                    self.fists_since = now
                elif now - self.fists_since > 450 and now - self.last_warp > 12000:
                    self.last_warp = now
                    self.together_at = -9999.0
                    self.last_ice = now  # لا تُطلق موجة الجليد عند فكّ القبضتين
                    events.append(_ev(
                        "timewarp",
                        (hands[0].palm[0] + hands[1].palm[0]) / 2,
                        (hands[0].palm[1] + hands[1].palm[1]) / 2,
                        0, -1,
                    ))
            else:
                self.fists_since = 0.0
        else:
            self.fists_since = 0.0

        # يدان معاً ثم تباعدهما => موجة جليد
        if len(hands) >= 2:
            diag = math.hypot(self.w, self.h)
            dist = _d(hands[0].palm, hands[1].palm) / diag
            if dist < 0.2:
                self.together_at = now
            elif dist > 0.4 and now - self.together_at < 900 and now - self.last_ice > 1800:
                self.last_ice = now
                self.together_at = -9999
                events.append(_ev(
                    "ice",
                    (hands[0].palm[0] + hands[1].palm[0]) / 2,
                    (hands[0].palm[1] + hands[1].palm[1]) / 2,
                    0, -1,
                ))
        elif now - self.together_at > 1200:
            self.together_at = -9999
        return events


def _ev(t: str, x: float, y: float, dx: float, dy: float) -> dict:
    return {"type": t, "x": x, "y": y, "dx": dx, "dy": dy}


def _centroid(tr) -> Pt:
    n = len(tr)
    return (sum(p[0] for p in tr) / n, sum(p[1] for p in tr) / n)


def _is_circle(tr, w: float, h: float) -> bool:
    if len(tr) < 14:
        return False
    xs, ys = [p[0] for p in tr], [p[1] for p in tr]
    bw, bh = max(xs) - min(xs), max(ys) - min(ys)
    diam = max(bw, bh)
    if diam < min(w, h) * 0.14:
        return False
    if min(bw, bh) / diam < 0.5:
        return False
    c = _centroid(tr)
    total = 0.0
    prev = math.atan2(tr[0][1] - c[1], tr[0][0] - c[0])
    for p in tr[1:]:
        a = math.atan2(p[1] - c[1], p[0] - c[0])
        da = a - prev
        while da > math.pi:
            da -= 2 * math.pi
        while da < -math.pi:
            da += 2 * math.pi
        total += da
        prev = a
    gap = math.hypot(tr[0][0] - tr[-1][0], tr[0][1] - tr[-1][1])
    return abs(total) > 5.2 and gap < diam * 0.6
