"""استخراج الميزات من نقاط اليد الـ 21 (مشترك بين التدريب والتشغيل الحي).

التطبيع يجعل الميزات لا تعتمد على: موضع اليد في الصورة، بُعدها عن الكاميرا (الحجم)،
ولا على دوران اليد في المستوى. وبهذا يتعلم المصنّف شكل الإصبع وليس مكان اليد.
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np

Pt = Tuple[float, float]

TIPS = (4, 8, 12, 16, 20)
# أزواج مسافات مهمة لتمييز الإيماءات (طرف-معصم، طرف-طرف، طرف-قاعدة)
_PAIRS = (
    [(0, t) for t in TIPS]
    + [(4, 8), (4, 12), (4, 16), (4, 20), (8, 12), (12, 16), (16, 20), (8, 20)]
    + [(t, b) for t, b in ((8, 5), (12, 9), (16, 13), (20, 17), (4, 5), (4, 17))]
)
N_FEATURES = 40 + len(_PAIRS)


def normalize(pts: Sequence[Pt]) -> np.ndarray:
    """يرجع مصفوفة (21, 2): المعصم في الأصل، طول (المعصم→قاعدة الوسطى) = 1، والوسطى للأعلى."""
    a = np.asarray(pts, dtype=np.float64).reshape(21, 2)
    a = a - a[0]
    v = a[9]
    size = float(np.hypot(v[0], v[1])) or 1e-6
    a = a / size
    # تدوير بحيث يصبح اتجاه المعصم→الوسطى (0, -1) أي للأعلى
    ang = math.atan2(v[1], v[0])
    rot = -math.pi / 2 - ang
    c, s = math.cos(rot), math.sin(rot)
    r = np.array([[c, -s], [s, c]])
    return a @ r.T


def extract(pts: Sequence[Pt]) -> np.ndarray:
    n = normalize(pts)
    d = [float(np.hypot(*(n[i] - n[j]))) for i, j in _PAIRS]
    return np.concatenate([n[1:].ravel(), np.asarray(d)])


def mirror(pts: Sequence[Pt]) -> list:
    """انعكاس أفقي (يد يسرى ↔ يمنى) لزيادة البيانات."""
    return [(-x, y) for x, y in pts]
