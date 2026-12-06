# -*- coding: utf-8 -*-
"""Разделение геологического листа на крупные смысловые объекты:
разрезы (целиком, со всеми подписями) + группа other_objects (штамп,
приложения, масштаб, прочие таблицы). Без распознавания отдельных скважин.

pip install opencv-python numpy
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeAlias

import cv2
import numpy as np

ImageSource: TypeAlias = str | Path | np.ndarray
BORDER = 10


@dataclass(slots=True)
class Well:
    x: float
    y0: int
    y1: int


@dataclass(slots=True)
class Profile:
    index: int
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 (exclusive)
    wells: list[Well] = field(default_factory=list)


@dataclass(slots=True)
class DetectedObject:
    kind: str
    bbox: tuple[int, int, int, int]
    area: int = 0


@dataclass(slots=True)
class SheetSplit:
    profiles: list[Profile] = field(default_factory=list)
    other_objects: list[DetectedObject] = field(default_factory=list)


# ----------------------------------------------------------------------
# Загрузка и маски
# ----------------------------------------------------------------------
def load_bgr(source: ImageSource) -> np.ndarray:
    if isinstance(source, np.ndarray):
        image = source.copy()
    else:
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        encoded = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Could not decode image: {path}")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        alpha = image[..., 3:4].astype(np.float32) / 255.0
        image = (image[..., :3].astype(np.float32) * alpha
                 + 255.0 * (1.0 - alpha)).clip(0, 255).astype(np.uint8)
    elif image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected grayscale, BGR or BGRA image")
    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return image


def _frame_mask(bgr: np.ndarray) -> np.ndarray:
    """Рамка листа: толстые нейтральные линии + длинные линии у краёв."""
    h, w = bgr.shape[:2]
    dark = (bgr.max(axis=2) < 110).astype(np.uint8)
    sat = bgr.max(axis=2).astype(int) - bgr.min(axis=2).astype(int)
    dark[sat > 40] = 0
    thick = cv2.dilate(cv2.erode(dark, np.ones((3, 3), np.uint8)),
                       np.ones((7, 7), np.uint8))
    ink = (bgr.min(axis=2) < 200).astype(np.uint8)
    lh = cv2.morphologyEx(ink, cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (max(1, int(w * 0.6)), 1)))
    lv = cv2.morphologyEx(ink, cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(1, int(h * 0.6)))))
    edge = np.zeros((h, w), np.uint8)
    my, mx = int(h * 0.10), int(w * 0.08)
    edge[:my, :] = 1
    edge[h - my:, :] = 1
    edge[:, :mx] = 1
    edge[:, w - mx:] = 1
    return np.maximum(thick, (lh | lv) * edge)


def _stamp_mask(bgr: np.ndarray) -> np.ndarray:
    """Сетки штампа/приложений в правом нижнем углу (чтобы их вертикали
    не принимались за скважины и не рождали лишний 'разрез')."""
    h, w = bgr.shape[:2]
    ink = (cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) < 220).astype(np.uint8)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, w // 45), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, h // 45)))
    grid = cv2.morphologyEx(ink, cv2.MORPH_OPEN, hk) | cv2.morphologyEx(ink, cv2.MORPH_OPEN, vk)
    grid = cv2.dilate(grid, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros((h, w), np.uint8)
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        if x > w * 0.60 and y > h * 0.50 and bw < w * 0.40 and bh < h * 0.45:
            mask[y:y + bh, x:x + bw] = 1
    return mask


# ----------------------------------------------------------------------
# Скважины — только внутренние якоря для поиска разрезов
# ----------------------------------------------------------------------
def find_wells(bgr: np.ndarray, frame: np.ndarray, seg_min: int = 30,
               merge_dx: float = 3.0, max_gap: int = 300, min_total: int = 110) -> list[Well]:
    ink = (bgr.min(axis=2) < 200).astype(np.uint8)
    vertical = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(1, seg_min))))
    _, _, stats, _ = cv2.connectedComponentsWithStats(vertical, 8)
    segments = sorted([tuple(s[:4]) for s in stats[1:] if s[2] <= 20],
                      key=lambda s: s[0] + s[2] / 2)
    groups: list[dict] = []
    for seg in segments:
        cx = seg[0] + seg[2] / 2
        for g in groups:
            if abs(g["cx"] - cx) <= merge_dx:
                g["seg"].append(seg)
                g["cx"] = float(np.mean([s[0] + s[2] / 2 for s in g["seg"]]))
                break
        else:
            groups.append({"cx": cx, "seg": [seg]})
    h, w = bgr.shape[:2]
    wells: list[Well] = []
    for g in groups:
        cx = g["cx"]
        if cx < BORDER or cx > w - BORDER:
            continue
        segs = sorted(g["seg"], key=lambda s: s[1])
        chains: list[list] = [[segs[0]]]
        for seg in segs[1:]:
            prev = chains[-1][-1]
            if seg[1] - (prev[1] + prev[3]) <= max_gap:
                chains[-1].append(seg)
            else:
                chains.append([seg])
        for chain in chains:
            if sum(s[3] for s in chain) < min_total:
                continue
            y0 = min(s[1] for s in chain)
            y1 = max(s[1] + s[3] for s in chain)
            x = int(round(cx))
            col = frame[y0:y1, max(0, x - 4):min(w, x + 5)]
            if col.size and col.any(axis=1).mean() > 0.3:
                continue  # это рамка, а не скважина
            wells.append(Well(float(cx), int(y0), int(y1)))
    return wells


def _empty_columns(ink: np.ndarray, y0: int, y1: int) -> np.ndarray:
    return ~ink[y0:y1].any(axis=0)


def _has_empty_gap(empty: np.ndarray, x0: int, x1: int, min_gap: int) -> bool:
    run = 0
    for e in empty[max(0, x0):min(len(empty), x1)]:
        run = run + 1 if e else 0
        if run >= min_gap:
            return True
    return False


def cluster_wells(wells: list[Well], ink: np.ndarray, min_gap: int = 20) -> list[list[Well]]:
    if not wells:
        return []
    parent = list(range(len(wells)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(wells):
        for j in range(i + 1, len(wells)):
            b = wells[j]
            top, bottom = max(a.y0, b.y0), min(a.y1, b.y1)
            if bottom - top < 0.3 * min(a.y1 - a.y0, b.y1 - b.y0):
                continue
            empty = _empty_columns(ink, top, bottom)
            if _has_empty_gap(empty, int(min(a.x, b.x)) + 6, int(max(a.x, b.x)) - 6, min_gap):
                continue
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj
    groups: dict[int, list[Well]] = {}
    for i, well in enumerate(wells):
        groups.setdefault(find(i), []).append(well)
    return list(groups.values())


# ----------------------------------------------------------------------
# 1) Выращивание крупной области разреза во все стороны до пустых полос
# ----------------------------------------------------------------------
def _grow_region(ink: np.ndarray, x0: int, x1: int, y0: int, y1: int,
                 min_gap: int, row_gap: int) -> tuple[int, int, int, int]:
    h, w = ink.shape
    empty_cols = ~ink[y0:y1].any(axis=0)
    xl, run = x0, 0
    for x in range(x0, -1, -1):
        run = run + 1 if empty_cols[x] else 0
        xl = x
        if run >= min_gap:
            xl = x + min_gap
            break
    xr, run = x1, 0
    for x in range(x1, w):
        run = run + 1 if empty_cols[x] else 0
        xr = x
        if run >= min_gap:
            xr = x - min_gap
            break
    empty_rows = ~ink[:, xl:xr + 1].any(axis=1)
    yt, run = y0, 0
    for y in range(y0, -1, -1):
        run = run + 1 if empty_rows[y] else 0
        yt = y
        if run >= row_gap:
            yt = y + row_gap
            break
    yb, run = y1, 0
    for y in range(y1, h):
        run = run + 1 if empty_rows[y] else 0
        yb = y
        if run >= row_gap:
            yb = y - row_gap
            break
    return (max(BORDER, xl), max(BORDER, yt),
            min(w - BORDER, xr + 1), min(h - BORDER, yb + 1))


def _union(a: tuple, b: tuple) -> tuple[int, int, int, int]:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _intersects(a: tuple, b: tuple) -> bool:
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def _merge_boxes(boxes: list[tuple], x_gap: int = 30, y_gap: int = 25) -> list[tuple]:
    merged: list[list[int]] = []
    for x0, y0, x1, y1 in sorted(boxes, key=lambda b: (b[1], b[0])):
        for m in merged:
            if (x0 <= m[2] + x_gap and x1 >= m[0] - x_gap
                    and y0 <= m[3] + y_gap and y1 >= m[1] - y_gap):
                m[0], m[1] = min(m[0], x0), min(m[1], y0)
                m[2], m[3] = max(m[2], x1), max(m[3], y1)
                break
        else:
            merged.append([x0, y0, x1, y1])
    return [tuple(m) for m in merged]


# ----------------------------------------------------------------------
# Главный вход: лист -> разрезы + other_objects
# ----------------------------------------------------------------------
def split_sheet(image: ImageSource, min_gap: int = 20, row_gap: int = 45,
                attach_gap: int = 35) -> SheetSplit:
    """min_gap  — пустая вертикальная полоса между разрезами (по X);
    row_gap — пустая горизонтальная полоса сверху/снизу разреза (по Y);
    attach_gap — на каком расстоянии подписи слева/справа ещё относятся к разрезу.
    """
    bgr = load_bgr(image)
    h, w = bgr.shape[:2]
    frame = _frame_mask(bgr)
    ink = (bgr.min(axis=2) < 250).astype(np.uint8)
    ink[frame > 0] = 0
    ink[:, :BORDER] = 0
    ink[:, w - BORDER:] = 0
    ink[:BORDER, :] = 0
    ink[h - BORDER:, :] = 0

    # 2) Скважины ищем на изображении без сеток штампа — иначе штамп
    #    порождает ложный третий "разрез".
    bgr_wells = bgr.copy()
    bgr_wells[_stamp_mask(bgr) > 0] = 255
    wells = find_wells(bgr_wells, frame)
    clusters = cluster_wells(wells, ink, min_gap=min_gap)
    clusters.sort(key=lambda c: (min(t.y0 for t in c), min(t.x for t in c)))

    profiles: list[Profile] = []
    for cluster in clusters:
        bbox = _grow_region(
            ink,
            int(min(t.x for t in cluster)), int(max(t.x for t in cluster)),
            min(t.y0 for t in cluster), max(t.y1 for t in cluster),
            min_gap, row_gap)
        profiles.append(Profile(len(profiles) + 1, bbox, list(cluster)))

    # 3) Компоненты: что внутри/рядом — присоединяем к разрезу,
    #    остальное — в other_objects.
    grouped = cv2.dilate(ink, np.ones((9, 9), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(grouped, 8)
    leftover: list[tuple] = []
    for label in range(1, count):
        x, y, bw, bh, area = map(int, stats[label])
        if area < 60 or bw < 6 or bh < 6 or bw > w * 0.85 or bh > h * 0.85:
            continue
        box = (x, y, x + bw, y + bh)
        assigned = False
        for p in profiles:
            if _intersects(box, p.bbox):
                p.bbox = _union(p.bbox, box)
                assigned = True
                break
        if not assigned:
            cy = (y + y + bh) / 2
            for p in profiles:
                px0, py0, px1, py1 = p.bbox
                if py0 <= cy <= py1 and (
                        (x + bw <= px0 and px0 - (x + bw) <= attach_gap)
                        or (x >= px1 and x - px1 <= attach_gap)):
                    if not any(_intersects(box, q.bbox) for q in profiles if q is not p):
                        p.bbox = _union(p.bbox, box)
                        assigned = True
                        break
        if not assigned:
            leftover.append(box)

    others = [DetectedObject("other", b, int(np.count_nonzero(ink[b[1]:b[3], b[0]:b[2]])))
              for b in _merge_boxes(leftover)]
    return SheetSplit(profiles=profiles, other_objects=others)


# ----------------------------------------------------------------------
# Сохранение
# ----------------------------------------------------------------------
def _save_png(path: Path, img: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", img)
    if not ok:
        raise OSError(f"Could not encode {path}")
    encoded.tofile(str(path))  # безопасно для кириллических путей


def save_sheet_split(image: ImageSource, result: SheetSplit,
                     output_dir: str | Path, padding: int = 6) -> dict[str, list[Path]]:
    bgr = load_bgr(image)
    h, w = bgr.shape[:2]
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    saved: dict[str, list[Path]] = {"profiles": [], "other_objects": []}

    def crop(box: tuple) -> np.ndarray:
        x0, y0, x1, y1 = box
        return bgr[max(0, y0 - padding):min(h, y1 + padding),
                   max(0, x0 - padding):min(w, x1 + padding)].copy()

    for p in profiles_sorted(result.profiles):
        path = root / f"profile_{p.index}.png"
        _save_png(path, crop(p.bbox))
        saved["profiles"].append(path)

    other_dir = root / "other_objects"
    other_dir.mkdir(exist_ok=True)
    for i, obj in enumerate(result.other_objects, start=1):
        path = other_dir / f"other_{i:03d}.png"
        _save_png(path, crop(obj.bbox))
        saved["other_objects"].append(path)

    debug = bgr.copy()
    for p in result.profiles:
        x0, y0, x1, y1 = p.bbox
        cv2.rectangle(debug, (x0, y0), (x1, y1), (0, 0, 255), 4)
        cv2.putText(debug, f"Profile {p.index}", (x0 + 6, max(30, y0 + 30)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
    for i, obj in enumerate(result.other_objects, start=1):
        x0, y0, x1, y1 = obj.bbox
        cv2.rectangle(debug, (x0, y0), (x1, y1), (0, 165, 255), 3)
        cv2.putText(debug, f"Other {i}", (x0, max(20, y0 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 120, 255), 2, cv2.LINE_AA)
    _save_png(root / "debug.png", debug)
    return saved


def profiles_sorted(profiles: list[Profile]) -> list[Profile]:
    return sorted(profiles, key=lambda p: (p.bbox[1], p.bbox[0]))



# ===== Детектор скважин (исходный алгоритм) =====
import os

os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

from pathlib import Path
import cv2
import numpy as np

MIN_SHAFT_FRAC = 0.18
MAX_TILT = 0.12
MERGE_X = 10
MIN_LINE_SUPPORT = 0.16
DARK_THR = 145
MAX_SAT = 115


def _gray(image):
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _dark_mask(image, thr=DARK_THR):
    gray = _gray(image)
    if image.ndim == 3:
        sat = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
        m = (gray < thr) & (sat < MAX_SAT)
    else:
        m = gray < thr
    return (m.astype(np.uint8) * 255)


def _adaptive_masks(image):
    g = _gray(image)
    masks = []
    for block, c in ((31, 7), (51, 9), (71, 11)):
        block = min(block, (min(g.shape) // 2) * 2 - 1)
        block = max(15, block | 1)
        m = cv2.adaptiveThreshold(
            g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, block, c
        )
        if image.ndim == 3:
            sat = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
            m[sat > 145] = 0
        masks.append(m)
    return masks


def _line_candidates(image, scale=1.0):
    h, w = image.shape[:2]
    gray = _gray(image)

    kh = max(31, int(round(h * 0.18)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, kh))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    profile = blackhat.astype(np.float32).mean(axis=0)
    profile = cv2.GaussianBlur(profile.reshape(1, -1), (1, 9), 0).ravel()

    # ИСПРАВЛЕНИЕ 1: понижаем порог для поиска пиков — ловим скважины с weaker signal
    peak_thr = max(18.0, float(np.percentile(profile, 95)) * 0.42)
    radius = max(3, int(round(5 * scale)))
    peaks = []
    for x in range(2, w - 2):
        if profile[x] < peak_thr:
            continue
        lo, hi = max(0, x - 2), min(w, x + 3)
        if profile[x] >= profile[lo:hi].max():
            if not peaks or x - peaks[-1] > max(18, int(22 * scale)):
                peaks.append(x)
            elif profile[x] > profile[peaks[-1]]:
                peaks[-1] = x

    candidates = []
    min_len = max(35, int(round(h * MIN_SHAFT_FRAC)))
    # ИСПРАВЛЕНИЕ 2: увеличиваем top_limit до 0.40 — ловим скважины, начинающиеся ниже
    top_limit = int(round(h * 0.40))

    for xp in peaks:
        response = np.zeros(h, dtype=np.float32)
        x_at_y = np.full(h, float(xp), dtype=np.float32)
        for y in range(h):
            x0, x1 = max(0, xp - radius), min(w, xp + radius + 1)
            row = blackhat[y, x0:x1]
            if row.size:
                j = int(np.argmax(row))
                response[y] = float(row[j])
                x_at_y[y] = float(x0 + j)

        row_thr = max(9.0, float(np.percentile(response, 90)) * 0.22)
        active = response >= row_thr

        active_u8 = active.astype(np.uint8).reshape(-1, 1)
        close_k = cv2.getStructuringElement(
            cv2.MORPH_RECT, (1, max(3, int(round(7 * scale)) | 1))
        )
        active = cv2.morphologyEx(active_u8, cv2.MORPH_CLOSE, close_k).ravel() > 0

        ids = np.flatnonzero(active)
        if not len(ids):
            continue
        groups = []
        s = prev = int(ids[0])
        for yy in ids[1:]:
            yy = int(yy)
            if yy - prev > max(5, int(round(8 * scale))):
                groups.append((s, prev))
                s = yy
            prev = yy
        groups.append((s, prev))

        groups = [g for g in groups if g[1] - g[0] + 1 >= min_len]
        if not groups:
            continue
        y0, y1 = max(groups, key=lambda g: g[1] - g[0])
        if y0 > top_limit:
            continue

        ys = np.arange(y0, y1 + 1)
        xs = x_at_y[ys]
        weights = np.maximum(response[ys], 1).astype(np.float64)
        if len(ys) >= 10:
            a, b = np.polyfit(ys, xs, 1, w=np.sqrt(weights))
        else:
            a, b = 0.0, float(xp)
        if abs(a) > MAX_TILT:
            continue

        candidates.append({
            "a": float(a), "b": float(b),
            "y0": int(y0), "y1": int(y1),
            "score": float(response[y0:y1 + 1].mean() * (y1 - y0 + 1)),
            "source": "blackhat"
        })

    candidates.sort(key=lambda c: c["score"], reverse=True)
    merged = []
    y_ref = int(h * 0.20)
    for c in candidates:
        x_ref = c["a"] * y_ref + c["b"]
        found = None
        for k in merged:
            k_ref = k["a"] * y_ref + k["b"]
            if abs(x_ref - k_ref) < max(14, int(16 * scale)):
                found = k
                break
        if found is None:
            merged.append(c.copy())
        else:
            found["y0"] = min(found["y0"], c["y0"])
            found["y1"] = max(found["y1"], c["y1"])

    merged.sort(key=lambda c: c["a"] * y_ref + c["b"])
    return merged


def _refine_axis(image, candidate, scale=1.0):
    h, w = image.shape[:2]
    dark = _dark_mask(image, 180) > 0
    a, b = candidate["a"], candidate["b"]
    ys = np.arange(candidate["y0"], candidate["y1"] + 1)
    px, py = [], []
    band = max(3, int(5 * scale))
    for y in ys:
        xc = int(round(a * y + b))
        x0, x1 = max(0, xc - band), min(w, xc + band + 1)
        xx = np.flatnonzero(dark[y, x0:x1]) + x0
        if len(xx):
            d = np.abs(xx - xc)
            keep = d <= max(2, band // 2)
            if keep.any():
                px.append(float(np.mean(xx[keep])))
                py.append(float(y))
    if len(py) >= 12:
        py, px = np.asarray(py), np.asarray(px)
        aa, bb = np.polyfit(py, px, 1)
        residual = np.abs(px - (aa * py + bb))
        keep = residual < max(2.0, 2.5 * scale)
        if keep.sum() >= 10:
            aa, bb = np.polyfit(py[keep], px[keep], 1)
            a, b = float(aa), float(bb)

    ys = np.arange(h)
    xs = np.rint(a * ys + b).astype(int)
    valid = (xs >= 0) & (xs < w)
    hit = np.zeros(h, bool)
    for dx in (-2, -1, 0, 1, 2):
        xx = xs + dx
        ok = valid & (xx >= 0) & (xx < w)
        hit[ok] |= dark[ys[ok], xx[ok]]

    idx = np.flatnonzero(hit)
    if len(idx) == 0:
        return a, b, candidate["y0"], candidate["y1"]
    groups = []
    start = prev = int(idx[0])
    max_gap = max(5, int(10 * scale))
    for yy in idx[1:]:
        yy = int(yy)
        if yy - prev > max_gap:
            groups.append((start, prev))
            start = yy
        prev = yy
    groups.append((start, prev))
    relevant = [g for g in groups if g[1] >= candidate["y0"] - 10 and
                g[0] <= candidate["y1"] + 10 and g[1] - g[0] >= 8]
    if relevant:
        top, bottom = relevant[0][0], relevant[-1][1]
    else:
        top, bottom = candidate["y0"], candidate["y1"]
    return a, b, int(top), int(bottom)


def _dark_low_sat(image, thr):
    gray = _gray(image)
    if image.ndim == 3:
        sat = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
        return (gray < thr) & (sat < 110)
    return gray < thr


def _contour_segment(dark, y, xc, half):
    h, w = dark.shape
    if y < 0 or y >= h:
        return None
    x0 = max(0, xc - half)
    x1 = min(w, xc + half + 1)
    cols = np.flatnonzero(dark[y, x0:x1])
    if cols.size == 0:
        return None
    segs = []
    s = p = int(cols[0])
    for c in cols[1:]:
        c = int(c)
        if c - p > 2:
            segs.append((s, p))
            s = c
        p = c
    segs.append((s, p))
    lx = xc - x0
    for (a_, b_) in segs:
        if a_ <= lx <= b_:
            return (x0 + a_, x0 + b_)
    return None


def _contour_width_at(dark, y, xc, half):
    seg = _contour_segment(dark, y, xc, half)
    return 0 if seg is None else (seg[1] - seg[0] + 1)


def _shaft_present(dark, a, b, y, half, min_w=1):
    if y < 0 or y >= dark.shape[0]:
        return False
    xc = int(round(a * y + b))
    return _contour_width_at(dark, y, xc, half) >= min_w


def _find_arrow(image, a, b, shaft_top, scale=1.0):
    """
    ИСПРАВЛЕНИЕ 3: ищем треугольники ОСТРИЁМ ВВЕРХ (▲) и ВНИЗ (▼).
    На фото 3-4 треугольники направлены вниз.
    """
    h, w = image.shape[:2]
    dark = _dark_low_sat(image, 130)

    win_up = max(28, int(round(40 * scale)))
    win_down = max(4, int(round(8 * scale)))
    y0 = max(0, shaft_top - win_up)
    y1 = min(h - 1, shaft_top + win_down)
    if y1 - y0 < 8:
        return None

    half = max(10, int(round(16 * scale)))
    ys = list(range(y0, y1 + 1))
    widths = np.array(
        [_contour_width_at(dark, y, int(round(a * y + b)), half) for y in ys],
        dtype=int,
    )
    n = len(widths)
    if n < 10:
        return None

    tip_max = max(3, int(round(4 * scale)))
    min_base = max(7, int(round(8 * scale)))
    max_base = max(20, int(round(26 * scale)))
    min_h = max(4, int(round(5 * scale)))
    max_h = max(22, int(round(26 * scale)))
    shaft_half = max(3, int(round(4 * scale)))

    found = []

    # Поиск треугольника остриём ВВЕРХ (▲): узкая вершина -> расширение -> основание
    for i in range(n):
        if not (1 <= widths[i] <= tip_max):
            continue
        j = i
        run_max = widths[i]
        peak_idx = i
        while j + 1 < n:
            j += 1
            if widths[j] < run_max - 1:
                break
            if widths[j] > run_max:
                run_max = widths[j]
                peak_idx = j
        h_tri = peak_idx - i
        if not (min_h <= h_tri <= max_h):
            continue
        if not (min_base <= run_max <= max_base):
            continue
        base_y = ys[peak_idx]
        check_y = min(h - 1, base_y + 3)
        if not _shaft_present(dark, a, b, check_y, shaft_half):
            continue
        dist_to_top = abs(base_y - shaft_top)
        if dist_to_top > max(20, int(round(24 * scale))):
            continue
        apex_y = ys[i]
        apex_x = int(round(a * apex_y + b))
        found.append((dist_to_top, apex_y, apex_x, 'up'))

    # Поиск треугольника остриём ВНИЗ (▼): основание -> сужение -> узкая вершина
    # Ищем паттерн: широкая база -> монотонное сужение -> узкий кончик
    for i in range(n - min_h):
        # Начинаем с широкой строки (основание)
        if not (min_base <= widths[i] <= max_base):
            continue
        # Идём вниз, ищем сужение
        j = i
        run_min = widths[i]
        tip_idx = i
        while j + 1 < n:
            j += 1
            if widths[j] > run_min + 1:
                break  # начало расширения
            if widths[j] < run_min:
                run_min = widths[j]
                tip_idx = j
        h_tri = tip_idx - i
        if not (min_h <= h_tri <= max_h):
            continue
        if not (1 <= run_min <= tip_max):
            continue
        # Над основанием должен быть ствол (или начало ствола)
        check_y = max(0, i - 3)
        if not _shaft_present(dark, a, b, check_y, shaft_half):
            continue
        dist_to_top = abs(i - shaft_top)
        if dist_to_top > max(20, int(round(24 * scale))):
            continue
        apex_y = ys[tip_idx]
        apex_x = int(round(a * apex_y + b))
        found.append((dist_to_top, apex_y, apex_x, 'down'))

    if not found:
        return None
    found.sort(key=lambda q: q[0])
    return found[0][1], found[0][2]


def _find_tick(image, a, b, shaft_bottom, scale=1.0):
    """
    ИСПРАВЛЕНИЕ 4: ослабляем проверку below_clear — на фото 1 у правой скважины
    забой находится в области с плюсами, которые мешают проверке.
    """
    h, w = image.shape[:2]
    dark = _dark_low_sat(image, 150)

    y_start = max(0, shaft_bottom - int(round(3 * scale)))
    y_end = min(h - 1, shaft_bottom + int(round(18 * scale)))

    min_len = max(6, int(round(8 * scale)))
    max_len = max(min_len + 2, int(round(30 * scale)))
    shaft_half = max(3, int(round(4 * scale)))

    best = None
    for y in range(y_start, y_end + 1):
        xc = int(round(a * y + b))
        seg = _contour_segment(dark, y, xc, max_len + 4)
        if seg is None:
            continue
        left, right = seg
        length = right - left + 1
        if not (min_len <= length <= max_len):
            continue
        center = (left + right) / 2.0
        if abs(center - xc) > max(3.0, 3.0 * scale):
            continue
        if not (left <= xc <= right):
            continue
        # Над чертой ствол есть
        if not _shaft_present(dark, a, b, max(0, y - 3), shaft_half):
            continue
        # ИСПРАВЛЕНИЕ: ослабляем проверку below_clear — допускаем шум ниже
        # Проверяем только ближайшую строку (dy=4), а не несколько
        below_clear = True
        by = min(h - 1, y + 4)
        if _contour_width_at(dark, by, int(round(a * by + b)), shaft_half) > 3:
            below_clear = False
        if not below_clear:
            continue
        score = abs(y - shaft_bottom)
        if best is None or score < best[0]:
            best = (score, y, int(round(center)))

    if best is None:
        return None
    return best[1], best[2]


def detect_wells(image, debug=False, scale=1.0, image_name=''):
    if image is None:
        raise ValueError("image is None")
    if image.ndim == 2:
        debug_img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        debug_img = image.copy()

    h, w = image.shape[:2]
    print(f"Размер изображения: {w}x{h}")

    project_root = Path(__file__).resolve().parent.parent.parent
    debug_dir = project_root / "debug_data"
    if debug:
        debug_dir.mkdir(parents=True, exist_ok=True)

    gray = _gray(image)
    candidates = _line_candidates(image, scale)
    print(f"Кандидатов стволов: {len(candidates)}")

    border = max(25, int(round(0.018 * w)))

    wells = []
    diag = []
    for c in candidates:
        a, b, shaft_top, shaft_bottom = _refine_axis(image, c, scale)
        if shaft_bottom - shaft_top < max(30, int(h * MIN_SHAFT_FRAC)):
            continue

        arrow = _find_arrow(gray, a, b, shaft_top, scale)
        tick = _find_tick(gray, a, b, shaft_bottom, scale)

        if arrow is not None:
            top_y, top_x = arrow
        else:
            top_y = int(shaft_top)
            top_x = int(round(a * top_y + b))

        if tick is not None:
            bottom_y, bottom_x = tick
        else:
            bottom_y = shaft_bottom
            bottom_x = int(round(a * bottom_y + b))

        if bottom_y <= top_y:
            continue

        x_center = int(round((top_x + bottom_x) / 2))

        if x_center < border or x_center > w - border:
            continue

        # Убираем дедупликацию — скважины могут быть вплотную
        wells.append({
            "x": x_center,
            "top_x": int(top_x),
            "bottom_x": int(bottom_x),
            "top_y": int(top_y),
            "bottom_y": int(bottom_y),
            "length_px": int(bottom_y - top_y),
            "angle": float(np.degrees(np.arctan(a))),
            "has_arrow": arrow is not None,
            "has_bottom_mark": tick is not None,
            "_shaft_top": shaft_top,
            "_shaft_bottom": shaft_bottom,
        })
        diag.append((arrow is not None, tick is not None))

    wells.sort(key=lambda q: q["x"])
    print(f"Итого найдено скважин: {len(wells)}")

    n_arrow = sum(1 for a_, t_ in diag if a_)
    n_tick = sum(1 for a_, t_ in diag if t_)
    print(f"[DIAG] arrow found: {n_arrow}/{len(diag)}, tick found: {n_tick}/{len(diag)}")

    if debug:
        for i, well in enumerate(wells):
            a = np.tan(np.radians(well["angle"]))
            b = well["top_x"] - a * well["top_y"]

            win_up = max(28, int(round(40 * scale)))
            win_down = max(4, int(round(8 * scale)))
            y0 = max(0, well["_shaft_top"] - win_up)
            y1 = min(h - 1, well["_shaft_top"] + win_down)
            xc = int(round(a * ((y0 + y1) / 2) + b))
            half = max(10, int(round(16 * scale)))
            cv2.rectangle(debug_img, (xc - half, y0), (xc + half, y1), (0, 200, 0), 1)

            y2 = max(0, well["_shaft_bottom"] - int(round(3 * scale)))
            y3 = min(h - 1, well["_shaft_bottom"] + int(round(18 * scale)))
            xc2 = int(round(a * ((y2 + y3) / 2) + b))
            cv2.rectangle(debug_img, (xc2 - 30, y2), (xc2 + 30, y3), (0, 0, 200), 1)

            col_top = (0, 255, 0) if well["has_arrow"] else (0, 165, 255)
            col_bot = (0, 0, 255) if well["has_bottom_mark"] else (0, 165, 255)
            cv2.line(debug_img, (well["top_x"], well["top_y"]),
                     (well["bottom_x"], well["bottom_y"]), (0, 255, 255), 1)
            cv2.circle(debug_img, (well["top_x"], well["top_y"]), 6, col_top, 2)
            cv2.circle(debug_img, (well["bottom_x"], well["bottom_y"]), 6, col_bot, 2)
            cv2.drawMarker(debug_img, (int(round(a * well["_shaft_top"] + b)), well["_shaft_top"]),
                           (255, 255, 255), cv2.MARKER_TILTED_CROSS, 8, 1)
            cv2.drawMarker(debug_img, (int(round(a * well["_shaft_bottom"] + b)), well["_shaft_bottom"]),
                           (255, 255, 255), cv2.MARKER_TILTED_CROSS, 8, 1)
            cv2.putText(debug_img, f"#{i + 1}",
                        (well["x"] + 20, (well["top_y"] + well["bottom_y"]) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 0, 0), 2)

        cv2.imwrite(str(debug_dir / f"{image_name}debug_wells_result.png"), debug_img)
        print(f"Отладочные изображения сохранены в: {debug_dir}")

    return wells if not debug else (wells, debug_img)
# ===== Границы слоев (detect_layers_borders.py) =====
# ============================================================
#  ПАРАМЕТРЫ
# ============================================================
_layers_BAND = 3
_layers_LINE_LEN = 25
_layers_ANGLES = (-35, -28, -21, -14, -7, 0, 7, 14, 21, 28, 35)
_layers_MIN_SPAN = 70

# --- линзы ---
_layers_LENS_BAND = 8
_layers_LENS_GAP = 1
_layers_LENS_TOL = 1
_layers_LENS_MIN_WIDE = 24   # красная область должна быть широкой (линза-линия)...
_layers_LENS_MIN_TALL = 10   # ...или высокой (вертикальный бар); точка не проходит

# --- ТОЧНЫЙ красный (против оранжевых точек) ---
_layers_RED_HUE_MAX = 10     # OpenCV hue: красный = 0..10 и 170..179 (оранжевый 14-25 отсекается)
_layers_RED_HUE_MIN = 170
_layers_RED_SAT = 120
_layers_RED_VAL = 60
_layers_RED_G_RATIO = 0.45   # G < 0.45*R  (у оранжевого G/R ~0.55-0.6 -> не проходит)
_layers_RED_B_RATIO = 0.60   # B < 0.60*R

_layers_DARK_VAL = 160
_layers_DARK_SAT = 110


def _layers_gray(image):
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _layers_hsv(image):
    bgr = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)


def _layers_line_kernel(length, angle_deg):
    rad = np.deg2rad(angle_deg)
    dx = int(round(np.cos(rad) * (length - 1) / 2))
    dy = int(round(np.sin(rad) * (length - 1) / 2))
    size = 2 * max(abs(dx), abs(dy)) + 1
    k = np.zeros((size, size), np.uint8)
    c = size // 2
    cv2.line(k, (c - dx, c - dy), (c + dx, c + dy), 1, 1)
    return k


def _layers_long_lines(mask, length, angles=_layers_ANGLES):
    out = np.zeros_like(mask)
    for ang in angles:
        k = _layers_line_kernel(length, ang)
        out = cv2.bitwise_or(out, cv2.morphologyEx(mask, cv2.MORPH_OPEN, k))
    return out


def _layers_red_mask(image):
    """
    Строго красный: узкий hue + низкие G/B относительно R.
    Оранжевые точки (hue 14-25, G/R ~0.55) и лососевая заливка не проходят.
    """
    bgr = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    B, G, R = (bgr[:, :, i].astype(np.int32) for i in range(3))

    hue_ok = (h <= _layers_RED_HUE_MAX) | (h >= _layers_RED_HUE_MIN)
    rgb_ok = (R > _layers_RED_VAL) & (G < _layers_RED_G_RATIO * R) & (B < _layers_RED_B_RATIO * R)
    red = hue_ok & (s > _layers_RED_SAT) & rgb_ok
    return (red.astype(np.uint8)) * 255


def _layers_masks(image, dark_val=None):
    hsv = _layers_hsv(image)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    dark = ((v < (_layers_DARK_VAL if dark_val is None else dark_val)) & (s < 35)).astype(np.uint8) * 255
    return dark, _layers_red_mask(image)


def _layers_axis_x(well, y):
    ty, tx = well["top_y"], well["top_x"]
    by, bx = well["bottom_y"], well["bottom_x"]
    if by == ty:
        return float(tx)
    return tx + (bx - tx) * (y - ty) / (by - ty)


def _layers_runs(active, y_lo, y_hi, gap=2):
    runs = []
    y = y_lo
    while y <= y_hi:
        if active[y]:
            s = y
            last = y
            yy = y
            while yy + 1 <= y_hi:
                if active[yy + 1]:
                    last = yy + 1
                    yy += 1
                elif yy + 1 + gap <= y_hi and active[yy + 1:yy + 1 + gap + 1].any():
                    yy += 1
                else:
                    break
            runs.append((s, last))
            y = last + 1
        else:
            y += 1
    return runs


def _layers_trace_side(mask, xc, yc, direction, scale):
    """Beam search: continuous, locally smooth path, allowing short gaps."""
    h, w = mask.shape
    reach = max(35, round(90 * scale))
    gap_limit = max(2, round(3 * scale))
    # state: (cost, y, last slope, gap, hits, first slope)
    states = [(0., yc, None, 0, 0, None)]
    best = None
    for d in range(1, reach + 1):
        x = xc + direction * d
        if not 0 <= x < w:
            break
        nxt = {}
        for cost, y, slope, gap, hits, first in states:
            for dy in range(-2, 3):
                yy = y + dy
                if not 0 <= yy < h or (slope is not None and abs(dy-slope)>2):
                    continue
                hit = bool(mask[yy, x])
                ng = 0 if hit else gap+1
                if ng > gap_limit:
                    continue
                nc = cost + (0 if hit else 2.5) + .12*abs(dy) + (.35*abs(dy-slope) if slope is not None else 0)
                nf = dy if first is None else first
                v = (nc, yy, dy, ng, hits+int(hit), nf)
                key = (yy, dy, ng, nf)
                if key not in nxt or nc < nxt[key][0]:
                    nxt[key] = v
        if not nxt:
            break
        states = sorted(nxt.values(), key=lambda v:v[0])[:18]
        good = [v for v in states if v[4]/d >= .80 and v[3]==0]
        if good:
            v = good[0]
            best = (d, v[0], v[5])
    return best


def _layers_find_crossings(dark, well, scale, seed=None):
    h,w = dark.shape
    ty,by = well['top_y'],well['bottom_y']
    # Short directional openings generate candidates, not final decisions.
    if seed is None:
        seed = _layers_long_lines(dark, max(7,round(11*scale)), tuple(range(-70,71,5)))
    band = max(2,round(3*scale))
    active = np.zeros(h,bool)
    for y in range(max(0,ty),min(h,by+1)):
        x=round(_layers_axis_x(well,y))
        active[y]=bool(seed[y,max(0,x-band):min(w,x+band+1)].any())
    found=[]
    margin=max(3,round(5*scale))
    min_side=max(12,round(23*scale))
    min_total=max(35,round(70*scale))
    for lo,hi in _layers_runs(active,max(0,ty+margin),min(h-1,by-margin),gap=1):
        mid=(lo+hi)//2
        # Near-axis exact ink pixels, prefer the middle of a thick stroke.
        scores=[]
        for y in sorted(range(lo,hi+1),key=lambda v:abs(v-mid))[:15]:
            x=round(_layers_axis_x(well,y))
            if not 0<=x<w or not dark[y,x]:
                continue
            l=_layers_trace_side(dark,x,y,-1,scale)
            r=_layers_trace_side(dark,x,y,1,scale)
            if not l or not r or min(l[0],r[0])<min_side or l[0]+r[0]<min_total:
                continue
            # At crossing, tangents should approximately agree (opposite directions).
            if abs(l[2]+r[2])>2:
                continue
            scores.append((l[0]+r[0]-.8*(l[1]+r[1])-.8*abs(y-mid),y))
        if scores:
            found.append(max(scores)[1])
    return _layers_dedup_sorted(found,tol=max(2,round(3*scale)))


def _layers_dedup_sorted(vals, tol=3):
    vals = sorted(int(v) for v in vals)
    out = []
    for v in vals:
        if not out or v - out[-1] > tol:
            out.append(v)
    return out


def _layers_detect_lens_intervals(red, well, h, w, scale=1.0, return_pairs=False):
    """Connected red shapes; retain thin elongated strokes and tall bars."""
    ty,by=well['top_y'],well['bottom_y']
    band=max(3,round(5*scale))
    # Local horizontal closing bridges scan breaks and the dark shaft.
    # Original pixels are used for measuring thickness, not the closed mask.
    k=max(3,round(7*scale)|1)
    closed=cv2.morphologyEx(red,cv2.MORPH_CLOSE,np.ones((1,k),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(closed,8)
    intervals=[]
    for i in range(1,n):
        x,y,bw,bh,area=map(int,stats[i])
        if y>by or y+bh<=ty:
            continue
        if not (bw>=max(9,round(12*scale)) or bh>=max(8,round(10*scale))):
            continue
        # Reject compact small dots; preserve long hairline lenses.
        if max(bw,bh)<max(18,round(24*scale)) and max(bw,bh)/max(1,min(bw,bh))<2.3:
            continue
        hits=[]
        for yy in range(max(ty,y,0),min(by+1,y+bh,h)):
            xc=round(_layers_axis_x(well,yy))
            a,b=max(0,x,xc-band),min(w,x+bw,xc+band+1)
            if a<b and np.any((labels[yy,a:b]==i)&(red[yy,a:b]>0)):
                hits.append(yy)
        if not hits:
            continue
        # Prefer the narrow central band to avoid inflating inclined lenses.
        central=[]
        for yy in hits:
            xc=round(_layers_axis_x(well,yy))
            a,b=max(0,xc-1),min(w,xc+2)
            if np.any((labels[yy,a:b]==i)&(red[yy,a:b]>0)):
                central.append(yy)
        # If the shaft hides the red pixels, use closest side evidence.
        rows=central or hits
        intervals.append((min(rows),max(rows)))
    # Сплошной красный брусок на оси ствола (маркер рудного интервала): компактный, но «залитый».
    # Раньше отбрасывался как точка (на разрезах меньшего разрешения брусок ~9x17 px).
    n2, _lab2, st2, _ = cv2.connectedComponentsWithStats((red > 0).astype(np.uint8), 8)
    min_side = max(4, round(5 * scale))
    for i in range(1, n2):
        x, y, bw, bh, area = map(int, st2[i])
        if y > by or y + bh <= ty or bw < min_side or bh < min_side or bw > max(20, round(24 * scale)):
            continue
        if area < 0.6 * bw * bh:
            continue
        xc = _layers_axis_x(well, y + bh / 2)
        if not (x - 3 <= xc <= x + bw + 3):
            continue
        a, b = y, y + bh - 1
        if any(min(b, e) - max(a, s) >= 0.5 * (b - a + 1) for s, e in intervals):
            continue
        intervals.append((a, b))
    if return_pairs:
        return sorted(set(intervals))
    return sorted(set(v for pair in intervals for v in pair))


def detect_layers_borders(image, wells, debug=False, scale=1.0, image_name='', dark_val=None):
    if image is None:
        raise ValueError("image is None")
    h, w = image.shape[:2]

    dark, red = _layers_masks(image, dark_val)
    seed = _layers_long_lines(dark, max(7,round(11*scale)), tuple(range(-70,71,5)))


    project_root = Path(__file__).resolve().parent.parent.parent
    debug_dir = project_root / "debug_data"
    if debug:
        debug_dir.mkdir(parents=True, exist_ok=True)
    #     debug_dir.mkdir(parents=True, exist_ok=True)
    #     cv2.imwrite(str(debug_dir / f"{image_name}debug_layerlines.png"), layer_lines)
    #     cv2.imwrite(str(debug_dir / f"{image_name}debug_red.png"), red)

    results = []
    dbg = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    for wi, well in enumerate(wells):
        ty, by = well["top_y"], well["bottom_y"]

        layer_y = _layers_find_crossings(dark, well, scale, seed)
        lens_pairs = _layers_detect_lens_intervals(red, well, h, w, scale, return_pairs=True)
        lens_y = sorted(set(v for pair in lens_pairs for v in pair))
        lens_only = sorted(set(lens_y))
        # Never merge two close lens edges (even one pixel apart).
        all_y = sorted(set(lens_only + [y for y in layer_y
                                       if not any(abs(y-v)<=2 for v in lens_only)]))

        results.append({
            "well_index": wi,
            "all_borders": [int(y - ty) for y in all_y],
            "lens_borders": [int(y - ty) for y in lens_only],
            "all_y": all_y,
            "lens_y": lens_only,
            "lens_pairs": [(int(a), int(b)) for a, b in lens_pairs],
        })

        if debug:
            cv2.line(dbg, (well["top_x"], ty), (well["bottom_x"], by), (255, 255, 0), 1)
            for y in all_y:
                xc = int(round(_layers_axis_x(well, y)))
                col = (0, 0, 255) if y in lens_only else (0, 200, 0)
                cv2.line(dbg, (xc - 14, y), (xc + 14, y), col, 2)

    if debug:
        cv2.imwrite(str(debug_dir / f"{image_name}debug_borders.png"), dbg)
        for wi, well in enumerate(wells):
            _layers_band_debug(image, well, wi, results[wi], debug_dir, image_name)
        print(f"Отладка границ сохранена в: {debug_dir}")

    return results


def _layers_band_debug(image, well, wi, res, debug_dir, image_name):
    h, w = image.shape[:2]
    ty, by = well["top_y"], well["bottom_y"]
    pad = 60
    xs = [int(round(_layers_axis_x(well, y))) for y in range(ty, by + 1)]
    x0, x1 = max(0, min(xs) - pad), min(w, max(xs) + pad + 1)
    if x1 - x0 < 20:
        return
    band = image[ty:by + 1, x0:x1].copy()
    if band.ndim == 2:
        band = cv2.cvtColor(band, cv2.COLOR_GRAY2BGR)
    for y in res["all_y"]:
        col = (0, 0, 255) if y in res["lens_y"] else (0, 200, 0)
        cv2.line(band, (0, y - ty), (band.shape[1], y - ty), col, 1)
        cv2.putText(band, f"{y - ty}px", (4, y - ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
    # cv2.imwrite(str(debug_dir / f"{image_name}debug_band_{wi}.png"), band)

# ===== OCR и сопоставление подписей =====
import re
import json
import math
import tempfile
from itertools import product

@dataclass(slots=True)
class PipelineConfig:
    min_gap: int = 20
    row_gap: int = 45
    attach_gap: int = 35
    padding: int = 45
    detector_scale: float = 1.0
    min_confidence: float = 0.0
    # Радиусы поиска в единицах медианной высоты текста.
    endpoint_x: float = 5.0
    top_y: float = 7.0
    bottom_y: float = 4.0
    bottom_label_mode: str = "auto"        # подпись у забоя: "depth" (глубина, м), "elevation" (абс. отметка) или "auto"
    layer_dark_val: int | None = None      # порог тёмного для границ слоёв (None = авто: 160/185/215)
    export_bottom_layer: bool = True      # добавлять последний слой от последней границы до забоя
    water_x: float = 5.0
    blue_h_min: int = 85
    blue_h_max: int = 135
    blue_s_min: int = 65
    blue_fraction: float = 0.45
    require_descending_levels: bool = True
    detect_layers: bool = True
    layer_scale: float = 1.0
    classify_materials: bool = True
    patterns_dir: str | Path = Path(__file__).resolve().parent / 'patterns'
    impurities_dir: str | Path = Path(__file__).resolve().parent / 'impurities'
    material_roi_width: int = 65
    material_scales: tuple = (0.25, 0.32, 0.40, 0.50, 0.65, 0.8, 1.0, 1.25, 1.5, 2.0)
    main_threshold: float = 0.4
    material_min_gap: float = 0.10
    impurity_threshold: float = 0.6
    min_impurity_ratio: float = 0.01
    # --- классификация материалов: расширенные параметры ---
    material_reach_max: int = 0          # макс. вынос ROI от оси скважины (px)
    material_margin: int = 2               # отступ ROI от линий границ (px)
    material_min_evidence: float = 12.0    # сколько компонент нужно, чтобы остановить расширение ROI
    material_scale_tol: float = 0.15       # (зарезервировано) допуск масштаба вокруг prior
    material_scale_hint: float | None = None   # известное отношение «размер символа на разрезе / в легенде» (если стабильно на всех листах; ~0.73 на примере)
    material_use_hatch: bool = True        # анализ штриховки (длинные параллельные линии)
    material_include_ends: bool = True     # классифицировать интервалы устье->1-я граница и последняя граница->забой
    material_ink_thr: int = 205            # серый < thr и S < ink_sat => чернила графики (тонкие штрихи светло-серые, 160-205)
    material_ink_sat: int = 90
    material_color_sat: int = 45           # цветные штрихи (кривые, подписи) => маскируются
    material_text_pad: int = 3             # расширение OCR-полигонов
    material_color_pad: int = 2            # расширение цветных/красных масок
    material_max_impurity_share: float = 0.35
    impurity_reference_width: int = 123
    retry_ocr: bool = True
    reverse_bottom_search: bool = True
    bottom_scale_tolerance: float = 0.25  # относительный допуск по глубине
    bottom_min_depth_units: float = 2.0  # минимум длины ствола в высотах текста
    material_min_area: float = 12000.0     # расширение ROI не останавливается, пока валидная площадь пласта меньше (px^2)
    material_stop_margin: float = 0.08     # отрыв top1/top2, при котором расширение ROI можно остановить
    detect_fill_impurities: bool = True   # сплошная серая заливка (гумусированная органика) как примесь


def recognize_clean_with_coords(image_path, allowed_pattern=None, *, ocr=None):
    """Glypho: не склеиваем независимые числа одной строки.

    Если OCR не дал отдельные координаты слов, неоднозначную строку
    пропускаем: координаты отдельных чисел нельзя достоверно восстановить.
    """
    if ocr is None:
        from glypho import Glypho
        ocr = Glypho(quality='balanced')
    document = ocr.recognize(str(image_path), timeout=180)
    results = []
    for line in document.lines:
        units = getattr(line, 'words', None)
        units = list(units) if units else []
        if not units or not all(hasattr(u, 'quad') and hasattr(u, 'text') for u in units):
            units = [line]
        for unit in units:
            text = str(unit.text).strip().replace('−', '-').replace(',', '.')
            text = re.sub(r'^(?:№|#|скв\.?)[\s]*', '', text, flags=re.I)
            if allowed_pattern is not None:
                text = re.sub(allowed_pattern, '', text)
            if not re.fullmatch(r'-?\d+(?:\.\d+)?', text):
                continue
            coords = [[float(q.x), float(q.y)] for q in unit.quad.points]
            confidence = getattr(unit, 'confidence', getattr(line, 'confidence', 1.0))
            results.append({'text': text, 'coords': coords,
                            'confidence': float(confidence if confidence is not None else 1.0)})
    return results


def recognize_text_quads(image_path, *, ocr=None):
    """Полигоны quad ВСЕХ найденных OCR слов (цифры, индексы пород N1-N2, βN, γPZ, «Гор.1200м», «К»...).
    Нужны только для маскирования при классификации материалов, поэтому без regexp-фильтра.
    Координаты — в системе изображения, переданного в OCR (для разреза — координаты кропа профиля)."""
    if ocr is None:
        from glypho import Glypho
        ocr = Glypho(quality='balanced')
    document = ocr.recognize(str(image_path), timeout=180)
    quads = []
    for line in document.lines:
        units = getattr(line, 'words', None)
        units = list(units) if units else []
        if not units or not all(hasattr(u, 'quad') for u in units):
            units = [line]
        for unit in units:
            try:
                quads.append([[float(q.x), float(q.y)] for q in unit.quad.points])
            except Exception:
                continue
    return quads


def _number_features(image, raw, cfg):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, w = image.shape[:2]
    numbers = []
    for item in raw:
        text = str(item['text']).replace(',', '.')
        if not re.fullmatch(r'-?\d+(?:\.\d+)?', text):
            continue
        conf = float(item.get('confidence', 1.0))
        if conf < cfg.min_confidence:
            continue
        pts = np.asarray(item['coords'], dtype=float)
        if pts.shape != (4, 2) or not np.isfinite(pts).all():
            continue
        x0, y0 = np.floor(pts.min(axis=0)).astype(int)
        x1, y1 = np.ceil(pts.max(axis=0)).astype(int) + 1
        x0, y0, x1, y1 = max(0,x0), max(0,y0), min(w,x1), min(h,y1)
        if x1 <= x0 or y1 <= y0:
            continue
        mask = np.zeros((y1-y0,x1-x0), np.uint8)
        cv2.fillPoly(mask, [np.rint(pts-[x0,y0]).astype(np.int32)], 1)
        roi = hsv[y0:y1,x0:x1]
        hue, sat, val = cv2.split(roi)
        ink = (mask > 0) & ((val < 190) | (sat >= cfg.blue_s_min))
        blue = ink & (hue >= cfg.blue_h_min) & (hue <= cfg.blue_h_max) & (sat >= cfg.blue_s_min)
        fraction = float(blue.sum()/max(1,ink.sum()))
        numbers.append(dict(id=len(numbers), text=text, value=float(text),
                            integer=bool(re.fullmatch(r'\d+',text)),
                            bbox=[int(x0),int(y0),int(x1),int(y1)],
                            x=float(pts[:,0].mean()), y=float(pts[:,1].mean()),
                            confidence=conf, blue=bool(blue.sum() >= 3 and fraction >= cfg.blue_fraction),
                            blue_fraction=fraction))
    return numbers


def _associate_wells(wells, numbers, cfg):
    """Подбираем совместно три разные подписи, затем исключаем конфликты."""
    unit = max(5., float(np.median([n['bbox'][3]-n['bbox'][1] for n in numbers]))) if numbers else 12.
    proposals = []
    for i, well in enumerate(wells):
        top, bottom = well['top_y'], well['bottom_y']
        upper, lower = [], []
        for n in numbers:
            if n['blue']:
                continue
            x0,y0,x1,y1 = n['bbox']
            for target, x, y, limit, direction in ((upper,well['top_x'],top,cfg.top_y,-1),
                    (lower,well['bottom_x'],bottom,cfg.bottom_y,1)):
                dx = max(x0-x, x-x1, 0)/unit
                dy = direction*(n['y']-y)/unit
                if dx <= cfg.endpoint_x and -0.65 <= dy <= limit:
                    score = dx + abs(dy)*0.7 + abs(n['x']-x)/unit*0.15
                    target.append((score,n))
        upper.sort(key=lambda t:t[0]); lower.sort(key=lambda t:t[0])
        for (sn,num),(se,mouth),(sb,base) in product(upper[:10],upper[:10],lower[:8]):
            if not num['integer'] or num['value'] < 1 or base['value'] <= 0 or len({num['id'],mouth['id'],base['id']}) != 3:
                continue
            if cfg.require_descending_levels and mouth['value'] < base['value']:
                continue
            # Номер обычно выше отметки устья; дробная отметка предпочтительна.
            penalty = max(0.,(num['y']-mouth['y'])/unit)*1.5
            penalty += 0.8*mouth['integer'] + 0.8*base['integer']
            proposals.append((sn+se+sb+penalty,i,num,mouth,base))
    used, assigned = set(), {}
    for score,i,num,mouth,base in sorted(proposals,key=lambda p:p[0]):
        ids = {num['id'],mouth['id'],base['id']}
        if i in assigned or used & ids:
            continue
        used.update(ids)
        assigned[i] = (num,mouth,base)
    # Голубые подписи привязываем к ближайшему стволу, не заимствуя у соседей.
    waters = {}
    for n in numbers:
        if not n['blue']:
            continue
        options = []
        for i,w in enumerate(wells):
            if not w['top_y']-unit <= n['y'] <= w['bottom_y']+unit:
                continue
            t = np.clip((n['y']-w['top_y'])/max(1,w['bottom_y']-w['top_y']),0,1)
            x = w['top_x']+t*(w['bottom_x']-w['top_x'])
            dx = abs(n['x']-x)/unit
            if dx <= cfg.water_x:
                options.append((dx,i))
        if options:
            score,i = min(options)
            if i in assigned:
                waters.setdefault(i,[]).append((score,n))
    return assigned, waters


# ======================================================================
# ===== Классификация материалов: patterns (основа) + impurities ======
# ======================================================================
# Идея (кратко):
#   1) эталоны из легенды -> «типы глифов» (форма+размер) + плотность + сигнатура штриховки;
#   2) для интервала [y_start, y_end] строится ROI-полигон ПЛАСТА (между трассированными
#      линиями границ), из него вычитаются ствол/каротаж, цветные штрихи, красные линзы,
#      OCR-полигоны; ROI адаптивно расширяется влево/вправо вдоль пласта;
#   3) компоненты ROI сопоставляются с типами глифов каждого класса (мультимасштаб),
#      штриховка сравнивается по углу/шагу параллельных линий;
#   4) примеси ищутся только среди компонент, которые основная порода НЕ объясняет;
#      найденные примеси стираются и основа пересчитывается.
# Зависимости: только cv2 + numpy.

_MAT_NB = 5                      # базовые признаки: [aspect, fill, solidity, stroke/L, dark]
_MAT_PD = 8                      # размытый нормированный патч формы NxN (чувствителен к повороту: + и × различимы)
_MAT_NF = _MAT_NB + _MAT_PD * _MAT_PD
_MAT_SIGB = np.array([0.30, 0.20, 0.20, 0.18, 10.0], np.float64)
_MAT_SIGPD = 0.30
_MAT_WB, _MAT_WP = 0.3, 0.7
_MAT_SIZE_SIG = 0.32
_MAT_TAU2 = 0.9
_MAT_EXT = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
_MAT_DOT_AREA = 5
_MAT_DOT_BOX = 3
_MAT_ANGLES = tuple(range(0, 180, 10))
_MAT_STEPS = (1.0, 1.6, 2.5, 4.0, 6.5, 10.0)   # множители material_roi_width


@dataclass(slots=True)
class MaterialClass:
    name: str
    kind: str                                  # 'pattern' | 'impurity'
    source: str = ''
    tfeat: np.ndarray | None = None            # (k, NF) центроиды типов глифов
    tsize: np.ndarray | None = None            # (k,) длинная сторона, px эталона
    tq: np.ndarray | None = None               # (k,) доля типа в эталоне
    density: float = 0.0                       # глифов на px^2 эталона
    n_glyphs: int = 0
    max_glyph: float = 0.0
    hatch: dict | None = None                  # {'theta','spacing','strength'}
    hue: float | None = None                   # для цветных глифов (вивианит)
    fill_gray: float | None = None             # для сплошной серой заливки
    notes: str = ''
    raster_ink: np.ndarray | None = None
    reference_area: float = 0.0
    variants: dict = field(default_factory=dict)


# ----------------------------------------------------------------------
# Признаки одной компоненты
# ----------------------------------------------------------------------
def _d_shape(F, cF):
    """(N,NF) x (k,NF) -> (N,k): нормированное расстояние формы (базовые признаки + патч 8x8)."""
    b = (((F[:, None, :_MAT_NB] - cF[None, :, :_MAT_NB]) / _MAT_SIGB) ** 2).mean(-1)
    A, B = F[:, _MAT_NB:], cF[:, _MAT_NB:]
    p = ((A * A).sum(1)[:, None] + (B * B).sum(1)[None] - 2.0 * (A @ B.T)) / (_MAT_SIGPD ** 2)
    return _MAT_WB * b + _MAT_WP * np.maximum(p, 0.0)


def _comp_feature(patch, area):
    """patch — bool-патч bbox одной компоненты. -> (вектор NF, длинная сторона).
    Колонка «dark» (последняя базовая) заполняется позже по яркости пикселей."""
    h, w = patch.shape
    L = float(max(h, w))
    f = np.zeros(_MAT_NF)
    f[0] = np.log((w + .5) / (h + .5))
    f[1] = area / float(w * h)
    f[2], f[3] = 1.0, 0.5
    u8 = np.ascontiguousarray(patch, dtype=np.uint8)
    padded = cv2.copyMakeBorder(u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cnts, _h = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        outer = max(cnts, key=len)
        if len(outer) >= 3:
            hull_area = cv2.contourArea(cv2.convexHull(outer))
            if hull_area > 1:
                f[2] = min(1.0, area / hull_area)
            perim = cv2.arcLength(outer, True)
            if perim > 0:
                f[3] = min(1.0, (2.0 * area / perim) / L)
    pr = cv2.resize(u8.astype(np.float32), (_MAT_PD, _MAT_PD), interpolation=cv2.INTER_AREA)
    pr = cv2.GaussianBlur(pr, (3, 3), 0.7)
    nrm = float(np.linalg.norm(pr))
    if nrm > 0:
        f[_MAT_NB:] = (pr / nrm).ravel()
    return f, L


def _empty_comps():
    return dict(feat=np.zeros((0, _MAT_NF)), L=np.zeros(0), cx=np.zeros(0), cy=np.zeros(0),
                area=np.zeros(0), cut=np.zeros(0, bool), bbox=np.zeros((0, 4), int))


def _extract_components(ink, valid, gray=None, min_area=2):
    """Компоненты чернил внутри valid. Компоненты, касающиеся края valid (границы пласта,
    маски шума), помечаются cut — они обрезаны и учитываются с малым весом."""
    work = (ink & valid).astype(np.uint8)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(work, 8)
    if n <= 1:
        return _empty_comps()
    ev = valid.astype(np.uint8)
    er = cv2.erode(ev, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    edge = (ev > 0) & (er == 0) & (work > 0)
    cutl = np.zeros(n, bool)
    if edge.any():
        cutl[np.unique(labels[edge])] = True
    keep = stats[1:, 4] >= min_area
    idx = np.flatnonzero(keep) + 1
    if len(idx) == 0:
        return _empty_comps()
    wv, hv, av = stats[idx, 2], stats[idx, 3], stats[idx, 4]
    feats = np.zeros((len(idx), _MAT_NF))
    Ls = np.maximum(wv, hv).astype(float)
    # Единый дескриптор для точек и других глифов: нет скачка от 3 к 4 px.
    for j,i in enumerate(idx):
        x,y,w_,h_,a = (int(v) for v in stats[i])
        feats[j],Ls[j]=_comp_feature(labels[y:y+h_,x:x+w_]==i,a)
    if gray is not None:      # тёмность: 1 - средняя яркость пикселей компоненты
        sums = np.bincount(labels.ravel(), weights=gray.ravel().astype(np.float64), minlength=n)
        feats[:, 4] = 1.0 - (sums[idx] / np.maximum(stats[idx, 4], 1)) / 255.0
    else:
        feats[:, 4] = 0.5
    return dict(feat=feats, L=Ls, cx=cents[idx, 0], cy=cents[idx, 1], area=av.astype(float),
                cut=cutl[idx], bbox=stats[idx, :4].astype(int))


# ----------------------------------------------------------------------
# Штриховка: углы / шаг параллельных линий
# ----------------------------------------------------------------------
def _hatch_observation(ink, valid, thickness, min_strength=0.25, min_lines=3):
    """Длинные параллельные линии в ROI (почти горизонтальные игнорируем: это слоистость).
    Длина ядра подстраивается под мощность пласта, чтобы тонкие слои тоже имели шанс."""
    ink = ink & valid
    tot = int(ink.sum())
    if tot < 30:
        return None
    Lk = int(np.clip(round(thickness), 13, 35)) | 1
    u8 = ink.astype(np.uint8)
    ops, cnt = [], np.zeros(len(_MAT_ANGLES))
    for i, a in enumerate(_MAT_ANGLES):
        if a in (0, 10, 170):
            ops.append(None)
            continue
        op = cv2.morphologyEx(u8, cv2.MORPH_OPEN, _layers_line_kernel(Lk, a))
        ops.append(op)
        cnt[i] = op.sum()
    sm = cnt + 0.5 * (np.roll(cnt, 1) + np.roll(cnt, -1))
    i = int(np.argmax(sm))
    if sm[i] <= 0:
        return None
    union = np.zeros_like(u8)
    for j in (i - 1, i, (i + 1) % len(_MAT_ANGLES)):
        if ops[j % len(_MAT_ANGLES)] is not None:
            union |= ops[j % len(_MAT_ANGLES)]
    theta = float(_MAT_ANGLES[i])
    strength = float(union.sum() / tot)
    ys, xs = np.nonzero(union)
    th = np.deg2rad(theta)
    p = -xs * np.sin(th) + ys * np.cos(th)
    hist = np.bincount((p - p.min()).astype(int)).astype(float)
    hist = np.convolve(hist, [.25, .5, .25], 'same')
    thr = 0.35 * hist.max()
    peaks = []
    for k in range(1, len(hist) - 1):
        if hist[k] >= thr and hist[k] >= hist[k - 1] and hist[k] > hist[k + 1]:
            if not peaks or k - peaks[-1] >= 4:
                peaks.append(k)
            elif hist[k] > hist[peaks[-1]]:
                peaks[-1] = k
    spacing = float(np.median(np.diff(peaks))) if len(peaks) >= 2 else None
    return dict(theta=theta, strength=strength, spacing=spacing, n_lines=len(peaks),
                present=bool(strength >= min_strength and len(peaks) >= min_lines))


def _hatch_match(obs, sig, s):
    if not obs or not obs['present'] or not sig:
        return 0.0
    dth = abs(obs['theta'] - sig['theta']) % 180
    dth = min(dth, 180 - dth)
    g = float(np.exp(-0.5 * (dth / 12.0) ** 2))
    if obs['spacing'] and sig.get('spacing'):
        g *= float(np.exp(-0.5 * (np.log(obs['spacing'] / (s * sig['spacing'])) / 0.35) ** 2))
    else:
        g *= 0.5
    return g


# ----------------------------------------------------------------------
# Загрузка эталонов (patterns / impurities)
# ----------------------------------------------------------------------
def _swatch_interior(bgr):
    """Срезает рамку свотча (длинные тёмные строки/столбцы у краёв)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    dark = gray < 150
    rows = np.flatnonzero(dark.mean(axis=1) > 0.6)
    cols = np.flatnonzero(dark.mean(axis=0) > 0.6)
    t = int(rows[rows < h * 0.3].max()) + 1 if (rows < h * 0.3).any() else 0
    b = int(rows[rows > h * 0.7].min()) if (rows > h * 0.7).any() else h
    l = int(cols[cols < w * 0.3].max()) + 1 if (cols < w * 0.3).any() else 0
    r = int(cols[cols > w * 0.7].min()) if (cols > w * 0.7).any() else w
    pad = 2 if (t or l or b < h or r < w) else 0
    t, l, b, r = t + pad, l + pad, b - pad, r - pad
    if b - t < 12 or r - l < 12:
        return bgr
    return bgr[t:b, l:r]


def _find_diagonal(ink):
    """Диагональный разделитель «1/2» в свотче: линия из угла в угол."""
    h, w = ink.shape
    diag = float(np.hypot(h, w))
    lines = cv2.HoughLinesP(ink.astype(np.uint8) * 255, 1, np.pi / 180, int(0.5 * diag),
                            minLineLength=int(0.8 * diag), maxLineGap=6)
    if lines is None:
        return None
    best = None
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        if abs(x2 - x1) >= 0.7 * w and abs(y2 - y1) >= 0.6 * h:
            ln = float(np.hypot(x2 - x1, y2 - y1))
            if best is None or ln > best[0]:
                best = (ln, (int(x1), int(y1), int(x2), int(y2)))
    return None if best is None else best[1]


def _side_of(line, x, y):
    x1, y1, x2, y2 = line
    return np.sign((x - x1) * (y2 - y1) - (y - y1) * (x2 - x1))


def _build_class(name, kind, source, ink, cfg, hue=None, fill_gray=None, hatch_ok=True, notes='', gray=None, reference_area=None):
    """Из бинарной маски чернил эталона строит типы глифов, плотность, штриховку."""
    H, W = ink.shape
    cls = MaterialClass(name=name, kind=kind, source=source, hue=hue, fill_gray=fill_gray, notes=notes)
    if fill_gray is not None:
        return cls
    valid = np.ones_like(ink, bool)
    cls.raster_ink = ink.copy()
    cls.reference_area = float(reference_area or (H*W))
    comps = _extract_components(ink, valid, gray,min_area=1)
    big = comps['L'] >= 0.9 * H
    if hatch_ok:
        obs = _hatch_observation(ink, valid, H)
        if obs is not None and obs['present']:
            cls.hatch = dict(theta=obs['theta'], spacing=obs['spacing'], strength=obs['strength'])
    sel = ~big if cls.hatch else np.ones(len(comps['L']), bool)
    if (sel & ~comps['cut']).sum() >= 2:
        sel &= ~comps['cut']
    F, L = comps['feat'][sel], comps['L'][sel]
    if len(L):
        order = np.argsort(-comps['area'][sel])
        cen, siz, cnt = [], [], []
        for i in order:
            best, bd = -1, 1e9
            if cen:
                ds = _d_shape(F[i:i + 1], np.array(cen))[0]
                for k in range(len(cen)):
                    d2 = 0.6 * ds[k] + 0.4 * ((np.log(L[i]) - np.log(siz[k])) / _MAT_SIZE_SIG) ** 2
                    if d2 < bd:
                        best, bd = k, d2
            if best >= 0 and bd < 1.0:
                n = cnt[best]
                cen[best] = (cen[best] * n + F[i]) / (n + 1)
                siz[best] = float(np.exp((np.log(siz[best]) * n + np.log(L[i])) / (n + 1)))
                cnt[best] = n + 1
            else:
                cen.append(F[i].copy()); siz.append(float(L[i])); cnt.append(1)
        cls.tfeat, cls.tsize = np.array(cen), np.array(siz)
        cls.tq = np.array(cnt, float) / sum(cnt)
        cls.n_glyphs = int(len(L))
        cls.max_glyph = float(L.max())
        cls.density = len(L) / max(cls.reference_area,1)
    return cls


def _load_swatch(path, kind, cfg):
    """Один файл эталона -> список MaterialClass (2 для свотчей, разделённых диагональю «1/2»)."""
    path = Path(path)
    bgr = _swatch_interior(load_bgr(path))
    # В архиве impurities образцы имеют ширину ~515px, patterns ~123px.
    # Сохраняем единый физический масштаб символов, а не произвольный DPI кропа.
    if kind == 'impurity' and bgr.shape[1] > 2 * cfg.impurity_reference_width:
        f = cfg.impurity_reference_width / bgr.shape[1]
        bgr = cv2.resize(bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    black = (gray < cfg.material_ink_thr) & (sat < cfg.material_ink_sat)
    colored = (sat >= cfg.material_color_sat) & (val < 235)
    name = path.stem

    # сплошная заливка без штриховки (например, гумусированная органика)
    if kind == "impurity" and colored.sum() < 0.002 * gray.size \
            and 12 <= 255 - float(np.median(gray)) <= 100 and float(gray.std()) < 8:
        return [_build_class(name, kind, str(path), black, cfg, fill_gray=float(np.median(gray)),
                             notes='fill')]

    hue = None
    ink = black
    if colored.sum() >= 10 and colored.sum() > 2 * black.sum():
        hue = float(np.median(hsv[:, :, 0][colored]))
        ink = colored
        # цветной эталон (вивианит): оттенок + форма

    diag = _find_diagonal(ink) if re.search(r"(?:#|\(|[- ])1(?:\)|[,; -]|$)", name) and "2" in name else None
    if diag is None:
        return [_build_class(name, kind, str(path), ink, cfg, hue=hue, gray=gray)]

    # --- свотч «1 / 2»: убираем диагональ и цифры, делим на две половины ---
    H, W = ink.shape
    yy, xx = np.mgrid[0:H, 0:W]
    x1, y1, x2, y2 = diag
    dist = np.abs((xx - x1) * (y2 - y1) - (yy - y1) * (x2 - x1)) / max(np.hypot(x2 - x1, y2 - y1), 1)
    clean = ink & (dist > 2.8)
    comps = _extract_components(clean, np.ones_like(clean, bool), gray)
    cand = []
    for j in range(len(comps['L'])):
        x, y, w_, h_ = comps['bbox'][j]
        cyy = y + h_ / 2
        if 0.13 * H <= h_ <= 0.36 * H and w_ <= 0.14 * W and h_ >= 1.25 * w_ and comps['area'][j] <= 120 \
                and (cyy >= 0.62 * H or cyy <= 0.38 * H):
            cand.append(j)
    digits = sorted(cand, key=lambda j: comps['bbox'][j][2])[:2] if len(cand) >= 2 else []
    side_ids = {}
    if len(digits) == 2:
        d1, d2 = digits  # более узкая «1»
        for k, j in enumerate((d1, d2), start=1):
            x, y, w_, h_ = comps['bbox'][j]
            side_ids[k] = _side_of(diag, x + w_ / 2, y + h_ / 2)
            clean[y:y + h_ + 1, x:x + w_ + 1] = False
        if side_ids[1] == side_ids[2]:
            side_ids = {1: side_ids[1], 2: -side_ids[1]}
    else:
        side_ids = {1: 1.0, 2: -1.0}
    out = []
    side_map = _side_of(diag, xx, yy)
    for k in (1, 2):
        part = clean & (side_map == side_ids[k])
        out.append(_build_class(f'{name}#{k}', kind, str(path), part, cfg, hue=hue, hatch_ok=False, gray=gray,
                                notes='split-1/2' + ('' if len(digits) == 2 else ' (digits not found)'), reference_area=float((side_map==side_ids[k]).sum())))
    return out


_MAT_LIB_CACHE: dict = {}


def _template_category(path):
    import unicodedata
    name = unicodedata.normalize('NFC', path.stem).lower().replace('ё','е').replace('_',' ')
    if path.stem.startswith('_') or any(k in name for k in (
        'положение контактов', 'тектонические швы', 'трещиноватости', 'катаклаза',
        'зеркала скольжения', 'первично-сероцвет', 'хлоритизирован',
        'каолинизирован', 'лимонитизирован', 'интенсивно обелен', 'интенсивно окислен')):
        return 'ignore'
    if any(k in name for k in ('вкрапленники', 'органическое вещество', 'растительных остатков',
                                'торфяники', 'обломки древесины', 'отпечатки')):
        return 'impurity'
    return 'pattern'


def load_material_library(cfg=None, force=False):
    cfg = cfg or PipelineConfig()
    key = (str(cfg.patterns_dir), str(cfg.impurities_dir), cfg.material_ink_thr,
           cfg.material_ink_sat, cfg.material_color_sat, cfg.impurity_reference_width)
    if not force and key in _MAT_LIB_CACHE:
        return _MAT_LIB_CACHE[key]
    lib = {'patterns': [], 'impurities': []}
    for folder, explicit in ((cfg.patterns_dir, False), (cfg.impurities_dir, True)):
        d = Path(folder)
        if not d.is_dir():
            raise FileNotFoundError(f'Папка эталонов не найдена: {d}')
        for p in sorted(d.iterdir()):
            if p.suffix.lower() not in _MAT_EXT: continue
            kind = _template_category(p)
            if kind == 'ignore': continue
            if explicit: kind = 'impurity'
            # Для органических примесей использовать отдельные чистые свотчи,
            # а не смешанные прямоугольники 1/2 из общей легенды.
            if not explicit and kind == 'impurity' and any(k in p.stem.lower() for k in
                ('растительных остатков', 'обломки древесины')):
                continue
            classes = _load_swatch(p, kind, cfg)
            lib['patterns' if kind == 'pattern' else 'impurities'].extend(
                c for c in classes if c.fill_gray is not None or c.tfeat is not None or c.hatch)
    if not lib['patterns']: raise ValueError('Нет допустимых эталонов пород')
    _MAT_LIB_CACHE[key] = lib
    return lib


# ----------------------------------------------------------------------
# Контекст профиля: маски шума, коридоры стволов
# ----------------------------------------------------------------------
class MaterialContext:
    def __init__(self):
        self.cache_trace = {}
        self.cache_roi = {}
        self.cache_res = {}

    def trace(self, well_id, well, y, direction, reach):
        key = (well_id, int(y), direction, int(reach))
        path = self.cache_trace.get(key)
        if path is None:
            x0 = int(round(_layers_axis_x(well, y)))
            path = _trace_line(self.trace_mask, x0, int(y), direction, reach)
            self.cache_trace[key] = path
        return path


def _trace_line(mask, x0, y0, direction, reach, max_gap=16, win=2):
    """Идёт по тонкой линии границы от точки пересечения со стволом; допускает разрывы
    (пунктир «предполагаемых» контактов). Возвращает y(d), d=0..n."""
    h, w = mask.shape
    path = [float(y0)]
    y, slope, gap = float(y0), 0.0, 0
    for d in range(1, reach + 1):
        x = x0 + direction * d
        if not 0 <= x < w:
            break
        yp = y + slope
        wn = win + int(abs(slope) * 1.5 + 0.5)
        lo, hi = max(0, int(round(yp)) - wn), min(h, int(round(yp)) + wn + 1)
        if lo >= hi:
            break
        idx = np.flatnonzero(mask[lo:hi, x])
        if idx.size:
            cand = idx + lo
            j = int(cand[np.argmin(np.abs(cand - yp))])
            a = j
            while a - 1 >= lo and mask[a - 1, x]:
                a -= 1
            b = j
            while b + 1 < hi and mask[b + 1, x]:
                b += 1
            ny = (a + b) / 2.0
            slope = float(np.clip(0.75 * slope + 0.25 * (ny - y), -1.0, 1.0))
            y, gap = ny, 0
        else:
            gap += 1
            if gap > max_gap:
                path = path[:len(path) - (gap - 1)]
                break
            y, slope = yp, slope * 0.95
        path.append(y)
    return np.asarray(path, np.float32)


def _estimate_corridor(ink_free, well, R=130, lo=10, hi=70):
    """Ширина коридора ствола+каротажной кривой слева/справа: плотность чернил по dx
    сравнивается с фоном на |dx|=100..130."""
    h, w = ink_free.shape
    ty, by = well['top_y'], well['bottom_y']
    ys = np.arange(max(0, ty + 4), min(h, by - 4))
    if len(ys) < 10:
        return 22, 22
    ax = np.array([_layers_axis_x(well, y) for y in ys])
    dxs = np.arange(-R, R + 1)
    xs = np.clip(np.rint(ax[:, None] + dxs[None]).astype(int), 0, w - 1)
    D = ink_free[ys[:, None], xs].mean(axis=0).astype(float)
    D = np.convolve(D, np.ones(5) / 5, 'same')
    bg = float(np.median(np.concatenate([D[:R - 99], D[R + 100:]])))
    thr = 1.6 * bg + 0.01

    def edge(sign):
        for k in range(3, R - 8):
            seg = D[R + sign * k: R + sign * (k + 8): sign] if sign > 0 else D[R - k - 7: R - k + 1]
            if (seg <= thr).all():
                return int(np.clip(k + 3, lo, hi))
        return hi
    return edge(-1), edge(+1)


def build_material_context(image, wells, layer_results=None, text_quads=None, cfg=None):
    """Один раз на профиль: маски чернил, длинных линий, шума и коридоров."""
    cfg = cfg or PipelineConfig()
    bgr = load_bgr(image) if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 \
        else image
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    ctx = MaterialContext()
    ctx.shape = (h, w)
    ctx.hue, ctx.sat, ctx.val = hsv[:, :, 0], sat, val
    ctx.gray = gray
    local = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((9,9),np.uint8))
    contrast = local.astype(np.int16) - gray.astype(np.int16)
    ctx.ink = ((gray < cfg.material_ink_thr) | ((gray < 245) & (contrast >= 12))) & (sat < cfg.material_ink_sat)
    ink255 = ctx.ink.astype(np.uint8) * 255
    lines = _layers_long_lines(ink255, 41, _layers_ANGLES) > 0
    ctx.lines = lines
    ctx.trace_mask = _layers_long_lines(ink255, 25, _layers_ANGLES) > 0
    ctx.ink_glyph = ctx.ink & ~cv2.dilate(lines.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)

    pc = 2 * cfg.material_color_pad + 1
    colored = (sat >= cfg.material_color_sat) & (val < 240)
    red = _layers_red_mask(bgr) > 0
    ctx.colored = cv2.dilate(colored.astype(np.uint8), np.ones((pc, pc), np.uint8)).astype(bool)
    red_d = cv2.dilate(red.astype(np.uint8), np.ones((pc + 2, pc + 2), np.uint8)).astype(bool)
    base = red_d.copy()
    if text_quads:
        tm = np.zeros((h, w), np.uint8)
        for q in text_quads:
            pts = np.rint(np.asarray(q, float)).astype(np.int32)
            if pts.shape == (4, 2):
                cv2.fillPoly(tm, [pts], 1)
        pt = 2 * cfg.material_text_pad + 1
        base |= cv2.dilate(tm, np.ones((pt, pt), np.uint8)).astype(bool)
    ctx.corridors = []
    free = ctx.ink & ~lines
    corr = np.zeros((h, w), np.uint8)
    for well in wells:
        cl, cr = _estimate_corridor(free, well)
        ctx.corridors.append((cl, cr))
        ty, by = well['top_y'], well['bottom_y']
        poly = np.array([[well['top_x'] - cl, ty], [well['top_x'] + cr, ty],
                         [well['bottom_x'] + cr, by], [well['bottom_x'] - cl, by]], np.int32)
        cv2.fillPoly(corr, [poly], 1)
    base |= corr.astype(bool)
    ctx.excl_base = base
    ctx.excl = base | ctx.colored
    return ctx


# ----------------------------------------------------------------------
# ROI-полигон пласта
# ----------------------------------------------------------------------
class _Roi:
    pass


def _compose(path_l, path_r, x0):
    xs = np.arange(x0 - (len(path_l) - 1), x0 + len(path_r))
    ys = np.concatenate([path_l[:0:-1], path_r])
    return xs, ys


def _get_paths(ctx, well_id, well, y, reach, flags):
    pl = ctx.trace(well_id, well, y, -1, reach)
    pr = ctx.trace(well_id, well, y, +1, reach)
    fb = 100
    if len(pl) < 25:
        pl = np.full(fb, float(y), np.float32); flags.add('boundary_untraced')
    if len(pr) < 25:
        pr = np.full(fb, float(y), np.float32); flags.add('boundary_untraced')
    return pl, pr


def _build_roi(ctx, well_id, well, top_b, bot_b, cfg):
    th0 = bot_b - top_b
    m = cfg.material_margin if th0 >= 16 else (max(1, cfg.material_margin - 1) if th0 >= 9 else 1)
    flags = set()
    reach = (cfg.material_reach_max or ctx.shape[1]) + 80
    xa = int(round(_layers_axis_x(well, top_b)))
    xb = int(round(_layers_axis_x(well, bot_b)))
    top_flags=set(); bottom_flags=set()
    tl,tr=_get_paths(ctx,well_id,well,top_b,reach,top_flags)
    bl,br=_get_paths(ctx,well_id,well,bot_b,reach,bottom_flags)
    if top_b!=well['top_y']: flags.update(top_flags)
    if bot_b!=well['bottom_y']: flags.update(bottom_flags)
    if top_b==well['top_y'] and bot_b==well['bottom_y']: flags.add('boundary_untraced')
    if bot_b == well['bottom_y'] and top_b != well['top_y']:
        # Забой — не контакт. Продолжаем верхнюю границу и отбираем только полосу породы под ней.
        bl,br=tl+th0,tr+th0
    if top_b == well['top_y'] and bot_b != well['bottom_y']:
        tl,tr=bl-th0,br-th0
    xsT, T = _compose(tl, tr, xa)
    xsB, B = _compose(bl, br, xb)
    xlo, xhi = max(xsT[0], xsB[0]), min(xsT[-1], xsB[-1])
    if xhi - xlo < 10:
        return None
    T = T[xlo - xsT[0]: xhi - xsT[0] + 1]
    B = B[xlo - xsB[0]: xhi - xsB[0] + 1]
    xs = np.arange(xlo, xhi + 1)
    ok = (B - T) >= (2 * m + 3)
    xm = int(np.clip(round((xa + xb) / 2), xlo, xhi)) - xlo
    if not ok[xm]:
        return None
    a = xm
    while a - 1 >= 0 and ok[a - 1]:
        a -= 1
    b = xm
    while b + 1 < len(ok) and ok[b + 1]:
        b += 1
    xs, T, B = xs[a:b + 1], T[a:b + 1], B[a:b + 1]
    h, w = ctx.shape
    x0c, x1c = int(max(0, xs[0])), int(min(w, xs[-1] + 1))
    y0c, y1c = int(max(0, np.floor(T.min()) + m)), int(min(h, np.ceil(B.max()) - m + 1))
    if x1c - x0c < 10 or y1c - y0c < 3:
        return None
    sel = (xs >= x0c) & (xs < x1c)
    xs, T, B = xs[sel], T[sel], B[sel]
    top_pts = np.stack([xs - x0c, T + m - y0c], 1)
    bot_pts = np.stack([xs[::-1] - x0c, B[::-1] - m - y0c], 1)
    poly = np.rint(np.concatenate([top_pts, bot_pts])).astype(np.int32)
    mask = np.zeros((y1c - y0c, x1c - x0c), np.uint8)
    cv2.fillPoly(mask, [poly], 1)
    mask = mask.astype(bool)
    roi = _Roi()
    roi.flags = flags
    roi.xs,roi.top_curve,roi.bottom_curve=xs,T,B
    roi.top_terminal=top_b==well['top_y']
    roi.bottom_terminal=bot_b==well['bottom_y']
    roi.x0, roi.y0 = x0c, y0c
    roi.poly = mask
    sl = (slice(y0c, y1c), slice(x0c, x1c))
    roi.valid = mask & ~ctx.excl[sl]
    roi.valid_nc = mask & ~ctx.excl_base[sl]
    roi.ink_all = ctx.ink[sl]
    roi.comps = _extract_components(ctx.ink_glyph[sl], roi.valid, ctx.gray[sl],min_area=1)
    c = roi.comps
    roi.thick = float(np.median(B - T))
    # положение компонент относительно оси скважины и коридора
    cl, cr = ctx.corridors[well_id]
    if len(c['cx']):
        ax = np.array([_layers_axis_x(well, y) for y in (c['cy'] + y0c)])
        dx = (c['cx'] + x0c) - ax
        c['dx'] = dx
        c['dist'] = np.where(dx < 0, -dx - cl, dx - cr)
    else:
        c['dx'] = np.zeros(0); c['dist'] = np.zeros(0)
    ymid = (top_b + bot_b) / 2.0
    axm = _layers_axis_x(well, ymid)
    cols = np.arange(x0c, x1c) - axm
    roi.col_dist = np.where(cols < 0, -cols - cl, cols - cr)
    roi.col_cnt = roi.valid.sum(axis=0)
    roi.max_dist = float(roi.col_dist[roi.col_cnt > 0].max()) if (roi.col_cnt > 0).any() else 0.0
    roi.axm = axm
    return roi


# ----------------------------------------------------------------------
# Метрика
# ----------------------------------------------------------------------
def _scaled_template(cls, scale):
    """Эталон растеризуется с тем же количеством пикселей, что и наблюдаемый символ.
    В частности, треугольник из 12px не сравнивается как идеальный вектор с треугольником 4px."""
    k=round(float(scale),3)
    if k in cls.variants: return cls.variants[k]
    if cls.raster_ink is None or abs(k-1.0)<1e-6: return cls
    h,w=cls.raster_ink.shape
    ww,hh=max(2,round(w*k)),max(2,round(h*k))
    raster=cv2.resize(cls.raster_ink.astype(np.float32),(ww,hh),interpolation=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR)
    # Мягкое порогование имитирует полутоновые края тонких линий на скане.
    ink=raster>= (0.20 if k<0.7 else 0.35)
    v=_build_class(cls.name,cls.kind,cls.source,ink,None,hue=cls.hue,hatch_ok=False,
                   reference_area=cls.reference_area*ww/w*hh/h)
    cls.variants[k]=v
    return v


def _omega(F,L,cls,s,d_shape=None):
    c=_scaled_template(cls,s)
    if c.tfeat is None or not len(c.tfeat):
        return np.zeros(len(F)),np.zeros(len(F),int)
    ds=_d_shape(F,c.tfeat)
    if 'гнейс' in cls.name.lower() or cls.name=='gneiss':
        # Зеркальные варианты асимметричного креста в одном классе.
        mirror=c.tfeat.copy()
        mirror[:,_MAT_NB:]=mirror[:,_MAT_NB:].reshape(-1,_MAT_PD,_MAT_PD)[:,:,::-1].reshape(len(mirror),-1)
        ds=np.minimum(ds,_d_shape(F,mirror))
    sig=np.where(c.tsize<=3,0.65,0.40)
    d_size=((np.log(np.maximum(L,1))[:,None]-np.log(np.maximum(c.tsize,1))[None])/sig[None])**2
    d2=.72*ds+.28*d_size
    t=d2.argmin(1)
    return np.exp(-.5*d2[np.arange(len(F)),t]/_MAT_TAU2),t


def _scales_for(cfg,prior):
    grid=set(cfg.material_scales)
    if prior:
        grid={s for s in grid if prior/1.5<=s<=prior*1.5}
        grid.update((prior*.85,prior,prior*1.15))
    return tuple(sorted(grid))


def _group_weights(F, L, w):
    """Вес группы однотипных компонент растёт как log(1+n), а не как n: густые точки
    не заглушают редкие, но характерные символы (треугольники, эллипсы)."""
    if len(F) < 2:
        return w.copy()
    pdc = F[:, _MAT_NB:].reshape(-1, 4, 2, 4, 2).mean((2, 4)).reshape(len(F), -1)   # 4x4 огрубление патча
    key = np.round(np.column_stack([F[:, :_MAT_NB] / (_MAT_SIGB * 1.5), pdc * 4.0, np.log(L) / 0.5])).astype(int)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    gw = np.where(cnt >= 2, np.log1p(cnt), 0.35)
    return w * (gw[inv] / cnt[inv])


def _score_main(F, L, w, area, hobs, classes, scales, wq=None, prior=None, lam=0.45):
    """Для каждого класса лучший масштаб и оценка в [0,1]."""
    neff = float(w.sum())
    if wq is None:
        wq = _group_weights(F, L, w) if len(F) else w
    wqs = float(wq.sum())
    rho_obs = neff / max(area, 1.0)
    res = []
    for ci, c in enumerate(classes):
        has_g = c.tfeat is not None and len(c.tfeat) > 0
        d_shape = None
        best = (-9.0, scales[0], 0.0, 0.0, 0.0, 0.0)
        for s in scales:
            glyph, E, miss, pen, hm = -0.5, 0.0, 0.0, 0.0, 0.0
            v = _scaled_template(c,s) if has_g else c
            if has_g and v.tfeat is not None and len(F) and neff > 0:
                om, t = _omega(F, L, c, s, d_shape)
                E = float((wq * om).sum() / max(wqs, 1e-9))
                miss = 0.0
                for j in range(len(v.tq)):
                    ej = v.tq[j] * v.density * area   # ожидаемое число символа в ROI по плотности эталона
                    if ej >= 2.5:
                        oj = float((w * om)[t == j].sum())
                        miss += v.tq[j] * float(np.clip(1.0 - oj / (0.6 * ej), 0, 1))
                pen = 0.0
                if v.n_glyphs >= 2 and rho_obs > 0 and v.density>0:
                    pen = float(np.clip((abs(np.log(rho_obs/v.density))-np.log(1.5))/np.log(3.0),0,1))
                glyph = E - .45*miss - .55*pen
            if c.hatch:
                hm = _hatch_match(hobs, c.hatch, s)
                score = 0.5 * hm + 0.5 * glyph if has_g else hm
            else:
                score = glyph
                if hobs and hobs['present']:
                    score -= 0.4 * min(1.0, hobs['strength'] / 0.6)
            if prior:
                score -= lam * abs(np.log(s / prior))
            if score > best[0]:
                best = (score, s, E, miss, pen, hm)
        res.append(best)
    return res


def _rank(res, classes, topn=3):
    order = sorted(range(len(classes)), key=lambda i: -res[i][0])
    top = [(classes[i].name, round(float(res[i][0]), 4), round(float(res[i][1]), 3)) for i in order[:topn]]
    detail = [dict(name=classes[i].name, coverage=round(float(res[i][2]), 3), missing=round(float(res[i][3]), 3),
                   density_penalty=round(float(res[i][4]), 3), hatch=round(float(res[i][5]), 3)) for i in order[:topn]]
    return top, order, detail


def _window_eval(ctx, roi, sel, Rk, lib, cfg, scales, prior=None):
    c = roi.comps
    cutw = 0.0 if int((~c['cut'][sel]).sum()) >= 8 else 0.3   # обрезанные обломки не оцениваем, если хватает целых
    wt = np.where(c['cut'][sel], cutw, 1.0)
    F, L = c['feat'][sel], np.maximum(c['L'][sel], 1.0)
    cs = roi.col_dist <= Rk
    area = float(roi.col_cnt[cs].sum())
    hobs = None
    if cfg.material_use_hatch and any(k.hatch for k in lib['patterns']) and area > 0:
        v = roi.valid.copy()
        v[:, ~cs] = False
        hobs = _hatch_observation(roi.ink_all, v, roi.thick)
    res = _score_main(F, L, wt, area, hobs, lib['patterns'], scales, prior=prior)
    top, order, detail = _rank(res, lib['patterns'])
    return dict(res=res, top=top, order=order, detail=detail, neff=float(wt.sum()), area=area, hobs=hobs)


def _classify_host(ctx, well_id, well, top_b, bot_b, lib, cfg, prior):
    key = (well_id, top_b, bot_b)
    if key not in ctx.cache_roi:
        ctx.cache_roi[key] = _build_roi(ctx, well_id, well, top_b, bot_b, cfg)
    roi = ctx.cache_roi[key]
    return _classify_roi(ctx, roi, lib, cfg, prior)


def _classify_roi(ctx, roi, lib, cfg, prior):
    out = dict(main=None, impurities=[], impurity_candidates=[], roi=None, flags=[], confident=False)
    if roi is None:
        out['flags'].append('roi_failed')
        return out
    out['flags'].extend(sorted(roi.flags))
    c = roi.comps
    scales = _scales_for(cfg, prior)
    dist = c['dist'] if len(c['L']) else np.zeros(0)
    Rk=max(cfg.material_roi_width,min(cfg.material_reach_max or ctx.shape[1],max(roi.max_dist,0)))
    sel=dist<=Rk
    ev=_window_eval(ctx,roi,sel,Rk,lib,cfg,scales,prior)
    steps=1
    F, L = c['feat'], np.maximum(c['L'], 1.0)
    wt_all = np.where(c['cut'], 0.3, 1.0)

    # ---------- примеси: только то, что основная порода не объясняет ----------
    best_main = lib['patterns'][ev['order'][0]]
    s_main = ev['res'][ev['order'][0]][1]
    idx = np.flatnonzero(sel)
    claimed = np.zeros(len(L), bool)
    imps = []
    if len(idx) and best_main.tfeat is not None:
        om_main, _ = _omega(F[idx], L[idx], best_main, s_main)
        resid = idx[om_main < 0.60]
    else:
        resid = idx
    neff_sel = float(wt_all[idx].sum()) if len(idx) else 0.0
    cand = {}
    HIT = 0.55
    if len(resid):
        # если компонента хорошо объясняется глифами ЛЮБОГО литологического класса (штрихи алевритов,
        # треугольники, эллипсы...) — это обычный литологический символ, а не примесь
        om_any = np.zeros(len(resid))
        for pc in lib['patterns']:
            if pc.tfeat is not None and len(pc.tfeat):
                o_, _t = _omega(F[resid], L[resid], pc, s_main)
                om_any = np.maximum(om_any, o_)
        # лучший масштаб для каждого класса; затем каждая компонента отдаётся ОДНОМУ классу (макс. omega)
        names, OM, SC = [], [], []
        for ic in lib['impurities']:
            if ic.tfeat is None or ic.hue is not None or ic.fill_gray is not None:
                continue
            ds = _d_shape(F[resid], ic.tfeat)
            bs = None
            for s in sorted({s_main * 0.85, s_main, s_main * 1.15}):
                om, _t = _omega(F[resid], L[resid], ic, s, ds)
                ne = float((wt_all[resid] * om * (om >= HIT)).sum())
                if bs is None or ne > bs[0]:
                    bs = (ne, s, om)
            if bs is not None and bs[0] > 0:
                names.append(ic); OM.append(bs[2]); SC.append(bs[1])
        if names:
            OM = np.array(OM)
            win = OM.argmax(0)
            for k, ic in enumerate(names):
                second=np.max(np.delete(OM,k,axis=0),axis=0) if len(names)>1 else np.zeros(len(resid))
                hits = (win == k) & (OM[k] >= max(HIT, cfg.impurity_threshold)) & (OM[k] > om_any + 0.09) & (OM[k] > second + 0.04) & ~c['cut'][resid]
                if hits.any():
                    nh = float(wt_all[resid][hits].sum())
                    ne = float((wt_all[resid][hits] * OM[k][hits]).sum())
                    cand[ic.name] = (ic, (ne, SC[k], resid[hits], nh, float(OM[k][hits].mean())))
    # цветные примеси (вивианит): свой слой чернил
    for ic in lib['impurities']:
        if ic.hue is None or ic.tfeat is None:
            continue
        sl = (slice(roi.y0, roi.y0 + roi.poly.shape[0]), slice(roi.x0, roi.x0 + roi.poly.shape[1]))
        dh = np.abs(ctx.hue[sl].astype(int) - ic.hue)
        dh = np.minimum(dh, 180 - dh)
        ink_c = (ctx.sat[sl] >= cfg.material_color_sat) & (dh <= 12) & (ctx.val[sl] < 235)
        cc = _extract_components(ink_c, roi.valid_nc, ctx.gray[sl], min_area=3)
        if len(cc['L']):
            cols=np.clip(np.rint(cc['cx']).astype(int),0,len(roi.col_dist)-1)
            m_ = (roi.col_dist[cols] <= Rk) & ~cc['cut']
            om, _t = _omega(cc['feat'][m_], np.maximum(cc['L'][m_], 1.0), ic, s_main)
            hits = om >= cfg.impurity_threshold
            if hits.any():
                wcc = np.where(cc['cut'][m_], 0.3, 1.0)
                ne = float((wcc[hits] * om[hits]).sum())
                cand[ic.name] = (ic, (ne, s_main, None, float((wcc[hits]).sum()), float(om[hits].mean())))
    for name, (ic, bs) in cand.items():
        ne, s_, hit_idx, nh, mean = bs
        big = ic.max_glyph * s_
        need = 1.2 if big >= 12 else (1.5 if big >= 7 else 2.5)
        share = nh / max(neff_sel + (nh if ic.hue is not None else 0), 1.0)
        evidence=dict(name=name,score=round(mean,3),count=round(nh,1),share=round(share,4),scale=round(s_,3))
        out['impurity_candidates'].append(evidence)
        # Для редких характерных включений не требуем 1% всех глифов большого пласта.
        enough = share >= cfg.min_impurity_ratio or (nh>=3 and mean>=.72)
        if ne >= need and mean >= cfg.impurity_threshold and enough:
            if share > cfg.material_max_impurity_share:
                out['flags'].append(f'impurity_too_dense:{name}')
                continue
            imps.append(dict(name=name, score=round(mean, 3), count=round(nh, 1), share=round(share, 3),
                             scale=round(s_, 3)))
            if hit_idx is not None:
                claimed[hit_idx] = True
    # ---------- пересчёт основы без найденных примесей ----------
    if claimed.any():
        sel2 = sel & ~claimed
        ev = _window_eval(ctx, roi, sel2, Rk, lib, cfg, scales, prior)
    out['impurities'] = imps
    if ev['neff'] < 2 and not (ev['hobs'] and ev['hobs']['present']):
        out['flags'].append('no_evidence')
        out['roi'] = dict(area=int(roi.valid.sum()), comps=int(ev['neff'] + 0.5), steps=steps,
                          reach=round(float(min(Rk, roi.max_dist)), 1), thickness=round(roi.thick, 1))
        return out
    top = ev['top']
    sc = sorted((r[0] for r in ev['res']), reverse=True)
    margin = sc[0] - sc[1] if len(sc) > 1 else sc[0]
    best_i = ev['order'][0]
    main = dict(name=lib['patterns'][best_i].name, score=round(float(sc[0]), 4), margin=round(float(margin), 4),
                scale=round(float(ev['res'][best_i][1]), 3), top3=top, detail=ev['detail'])
    confident = bool(sc[0] >= cfg.main_threshold and margin >= cfg.material_min_gap and ev['neff'] >= 4)
    if ev['neff'] < 4:
        out['flags'].append('few_evidence')
    if cfg.detect_fill_impurities:
        for ic in lib['impurities']:
            if ic.fill_gray is None:
                continue
            sl=(slice(roi.y0,roi.y0+roi.poly.shape[0]),slice(roi.x0,roi.x0+roi.poly.shape[1]))
            v=ctx.gray[sl]
            bgm=roi.valid & ~roi.ink_all
            if bgm.sum()>50:
                # Серая область должна быть связной заливкой, а не набором серых штрихов.
                gm=(np.abs(v.astype(float)-ic.fill_gray)<=7)&(ctx.sat[sl]<20)&bgm
                gm=cv2.morphologyEx(gm.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
                _,_,st,_=cv2.connectedComponentsWithStats(gm,8)
                coherent=sum(int(a) for a in st[1:,4] if a>=max(50,.01*bgm.sum()))
                fr=coherent/max(1,int(bgm.sum()))
                if fr>=.03:
                    q=dict(name=ic.name,score=round(fr,3),count=0,share=round(fr,3),scale=1.)
                    out['impurity_candidates'].append(q)
                    if fr>=.20: imps.append(q)
    # ---------- однородность: левая/правая половины ----------
    selv = np.flatnonzero(sel & ~claimed)
    if len(selv) >= 14:
        halves = []
        for side in (c['dx'][selv] < 0, c['dx'][selv] >= 0):
            ii = selv[side]
            if len(ii) < 6:
                halves = []
                break
            wt = np.where(c['cut'][ii], 0.3, 1.0)
            cs = (roi.col_dist <= Rk)
            r_ = _score_main(F[ii], L[ii], wt, max(float(roi.col_cnt[cs & ((np.arange(len(cs))+roi.x0 < roi.axm) if len(halves)==0 else (np.arange(len(cs))+roi.x0 >= roi.axm))].sum()), 1.0), None,
                             lib['patterns'], (main['scale'],))
            sc_ = sorted([x[0] for x in r_], reverse=True)
            o = int(np.argmax([x[0] for x in r_]))
            halves.append((o, sc_[0], sc_[0] - sc_[1]))
        if len(halves) == 2 and halves[0][0] != halves[1][0] \
                and min(halves[0][1], halves[1][1]) >= cfg.main_threshold + 0.15 \
                and min(halves[0][2], halves[1][2]) >= 0.12:
            out['flags'].append('inhomogeneous_possible_missed_border')
    out['main'] = main
    out['impurities'] = imps
    out['confident'] = confident and 'inhomogeneous_possible_missed_border' not in out['flags'] and 'boundary_untraced' not in out['flags']
    out['roi'] = dict(area=int(roi.valid.sum()), comps=int(ev['neff'] + 0.5), steps=steps,
                      reach=round(float(min(Rk, roi.max_dist)), 1), thickness=round(roi.thick, 1))
    out['_n'] = ev['neff']
    return out


# ----------------------------------------------------------------------
# Интервалы и верхний уровень
# ----------------------------------------------------------------------
def _build_intervals(well, res, cfg):
    ty, by = well['top_y'], well['bottom_y']
    all_y = [int(y) for y in res['all_y'] if ty + 2 < y < by - 2]
    lens = set(int(v) for v in res.get('lens_y', []))
    pairs = set(tuple(p) for p in res.get('lens_pairs', []))
    layer_bounds = sorted(set([ty, by] + [y for y in all_y if y not in lens]))
    edges = ([ty] if cfg.material_include_ends else []) + all_y + ([by] if cfg.material_include_ends else [])
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        if (a, b) in pairs:
            kind = 'lens'
        elif a in lens or b in lens:
            kind = 'lens_part'
        else:
            kind = 'layer'
        top_b = a if a not in lens else max([y for y in layer_bounds if y < a] or [ty])
        bot_b = b if b not in lens else min([y for y in layer_bounds if y > b] or [by])
        out.append(dict(y_start=int(a), y_end=int(b), thickness=int(b - a), kind=kind,
                        top_border=int(top_b), bottom_border=int(bot_b)))
    return out


def _estimate_prior(results, cfg):
    """Профильный масштаб = медиана по УВЕРЕННЫМ интервалам, если их >= 4 и >= 60% согласуются (±20%)."""
    vals, wts = [], []
    for well_res in results:
        for iv in well_res:
            m = iv.get('main')
            if m and m['score'] >= 0.30 and iv.get('_n',0)>=12 and iv['kind']=='layer' and 'мелкозернистые' not in m['name'] and 'разнозернистые' not in m['name'] and (m['margin']>=0.05 or (len(m['top3'])>1 and abs(np.log(m['scale']/m['top3'][1][2]))<0.30)):
                vals.append(np.log(m['scale']))
                wts.append(min(iv.get('_n', 1.0), 40.0))
    if len(vals) < 2:
        return None
    v, wt = np.array(vals), np.array(wts)
    o = np.argsort(v)
    cw = np.cumsum(wt[o]) / wt.sum()
    med = float(v[o][np.searchsorted(cw, 0.5)])
    if (np.abs(v - med) <= np.log(1.2)).mean() < 0.6:
        return None
    return float(np.exp(med))


def _same_host_region(a,b):
    if a is None or b is None: return False
    if 'boundary_untraced' in a.flags or 'boundary_untraced' in b.flags: return False
    lo=max(int(a.xs[0]),int(b.xs[0])); hi=min(int(a.xs[-1]),int(b.xs[-1]))
    if hi-lo<35: return False
    x=np.arange(lo,hi+1)
    at=np.interp(x,a.xs,a.top_curve); ab=np.interp(x,a.xs,a.bottom_curve)
    bt=np.interp(x,b.xs,b.top_curve); bb=np.interp(x,b.xs,b.bottom_curve)
    tol=max(3.,min(10.,.1*min(a.thick,b.thick)))
    # Устья и забои — не реальные контакты; общая нижняя/верхняя граница всё равно нужна.
    if a.top_terminal!=b.top_terminal or a.bottom_terminal!=b.bottom_terminal: return False
    top_ok=np.mean(np.abs(at-bt)<=tol)>.75
    bottom_ok=np.mean(np.abs(ab-bb)<=tol)>.75
    if a.bottom_terminal and b.bottom_terminal: return top_ok and not a.top_terminal
    if a.top_terminal and b.top_terminal: return bottom_ok and np.mean(np.abs(at-bt)<=2*tol)>.6
    return top_ok and bottom_ok


def _union_host_regions(ctx,rois):
    roi=_Roi();roi.flags=set().union(*(r.flags for r in rois));roi.x0=min(r.x0 for r in rois);roi.y0=min(r.y0 for r in rois)
    x1=max(r.x0+r.poly.shape[1] for r in rois); y1=max(r.y0+r.poly.shape[0] for r in rois)
    roi.poly=np.zeros((y1-roi.y0,x1-roi.x0),bool)
    for r in rois:
        x,y=r.x0-roi.x0,r.y0-roi.y0
        roi.poly[y:y+r.poly.shape[0],x:x+r.poly.shape[1]]|=r.poly
    sl=(slice(roi.y0,y1),slice(roi.x0,x1))
    roi.valid=roi.poly&~ctx.excl[sl];roi.valid_nc=roi.poly&~ctx.excl_base[sl];roi.ink_all=ctx.ink[sl]
    roi.comps=_extract_components(ctx.ink_glyph[sl],roi.valid,ctx.gray[sl],min_area=1)
    roi.thick=float(np.median([r.thick for r in rois]));roi.axm=(roi.x0+x1)/2
    roi.comps['dx']=roi.comps['cx']+roi.x0-roi.axm
    roi.comps['dist']=np.zeros(len(roi.comps['cx']))
    roi.col_dist=np.zeros(x1-roi.x0);roi.col_cnt=roi.valid.sum(axis=0);roi.max_dist=0.
    return roi


def _pool_host_results(ctx,hosts,lib,cfg,prior):
    # Кластеризация с полной попарной согласованностью не склеивает разные пласты цепочкой.
    groups=[]
    for key,r in hosts.items():
        roi=ctx.cache_roi.get(key)
        if roi is None: continue
        for group in groups:
            if all(k[0]!=key[0] and _same_host_region(roi,ctx.cache_roi[k]) for k in group):
                group.append(key);break
        else: groups.append([key])
    for group in groups:
        if len(group)<2: continue
        pooled=_classify_roi(ctx,_union_host_regions(ctx,[ctx.cache_roi[k] for k in group]),lib,cfg,prior)
        m=pooled.get('main')
        if not m: continue
        strong={hosts[k]['main']['name'] for k in group if hosts[k].get('main') and hosts[k].get('confident')}
        if len(strong)>1 or (strong and m['name'] not in strong): continue
        # Используем общее решение, когда оно не противоречит локально уверенным результатам.
        for k in group:
            local=hosts[k];lm=local.get('main')
            if local['confident'] and not pooled['confident']: continue
            if lm and m['score']<lm['score']-.10 and m['name']!=lm['name']:continue
            local['main']=m
            local['confident']=pooled['confident']
            local['flags'].append('shared_layer_evidence')
            # Примеси оставляем локальными: не переносим включения из другой части пласта.


def classify_profile_materials(image, wells, layer_results, cfg=None, library=None, text_quads=None,
                               scale_prior=None, return_info=False):
    """Главная точка входа. image — BGR-кроп профиля (те же координаты, что у wells/layer_results).
    wells — результат detect_wells, layer_results — результат detect_layers_borders.
    text_quads — квады всех OCR-слов (recognize_text_quads), по желанию.
    -> по каждой скважине список интервалов:
       {y_start, y_end, thickness, kind, main{name,score,margin,scale,top3}, impurities[...],
        roi{...}, flags[...], confident}
    Два прохода: после первого оценивается профильный масштаб (prior), второй проход
    ограничивает перебор масштаба вокруг него — это стабилизирует узкие слои."""
    cfg = cfg or PipelineConfig()
    lib = library or load_material_library(cfg)
    ctx = build_material_context(image, wells, layer_results, text_quads, cfg)
    ivs = [_build_intervals(w, layer_results[i], cfg) for i, w in enumerate(wells)]

    def run(prior):
        hosts={}
        for wi,well in enumerate(wells):
            for iv in ivs[wi]:
                key=(wi,iv['top_border'],iv['bottom_border'])
                if key not in hosts: hosts[key]=_classify_host(ctx,wi,well,key[1],key[2],lib,cfg,prior)
        _pool_host_results(ctx,hosts,lib,cfg,prior)
        for wi,well in enumerate(wells):
            for iv in ivs[wi]:
                r=hosts[(wi,iv['top_border'],iv['bottom_border'])]
                for k in ('main','impurities','impurity_candidates','roi','flags','confident','_n'):
                    iv[k]=list(r.get(k,[])) if k in ('flags','impurities','impurity_candidates') else r.get(k)
                if iv['kind']!='layer': iv['flags'].append('classified_by_host_layer')
                if iv['thickness']<25: iv['flags'].append('thin')
    given = scale_prior or cfg.material_scale_hint
    run(given)
    prior = given
    if not given:
        prior = _estimate_prior(ivs, cfg)
        if prior:
            run(prior)
    for well_res in ivs:
        for iv in well_res:
            iv.pop('_n', None)
    return (ivs, dict(scale_prior=prior, context=ctx)) if return_info else ivs


# ----------------------------------------------------------------------
# Отладка
# ----------------------------------------------------------------------
def draw_materials_debug(image, wells, results, path=None, lib=None):
    """Рисует интервалы рядом со стволом: цвет = класс (по порядку), подпись = номер класса;
    таблица «номер -> имя» печатается в stdout (cv2.putText не умеет кириллицу)."""
    img = load_bgr(image) if not (isinstance(image, np.ndarray) and image.ndim == 3) else image.copy()
    names = {}
    rng = np.random.RandomState(7)
    palette = {}
    for wi, well in enumerate(wells):
        for iv in results[wi]:
            m = iv.get('main')
            if not m:
                continue
            nm = m['name']
            if nm not in names:
                names[nm] = len(names) + 1
                palette[nm] = tuple(int(v) for v in rng.randint(60, 230, 3))
            col = palette[nm]
            xc = int(round(_layers_axis_x(well, (iv['y_start'] + iv['y_end']) / 2)))
            ov = img.copy()
            cv2.rectangle(ov, (xc + 6, iv['y_start']), (xc + 34, iv['y_end']), col, -1)
            img = cv2.addWeighted(ov, 0.55, img, 0.45, 0)
            cv2.line(img, (xc - 12, iv['y_start']), (xc + 40, iv['y_start']), (0, 0, 0), 1)
            thick = 1 if iv['confident'] else 1
            cv2.putText(img, f"{names[nm]}{'' if iv['confident'] else '?'}", (xc + 38, (iv['y_start'] + iv['y_end']) // 2 + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 160) if iv['confident'] else (0, 120, 255), thick)
            for k, imp in enumerate(iv.get('impurities', [])):
                cv2.putText(img, '+i', (xc + 66 + 22 * k, (iv['y_start'] + iv['y_end']) // 2 + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 0, 160), 1)
    if path:
        cv2.imencode('.png', img)[1].tofile(str(path))
    return img, names


# ======================================================================
# ===== Экспорт в result.xlsx (формат по примеру «Разрез_1.xlsx») ======
# ======================================================================
import dataclasses
# Зависимость: openpyxl (только для записи/чтения xlsx).
#
# Пересчёт пикселей в метры (по каждой скважине отдельно):
#     m_per_px = глубина_забоя_м / (bottom_y - top_y)          # устье и забой + их уровни
#     отметка(y) = отметка_устья - (y - top_y) * m_per_px
#     глубина(y) = (y - top_y) * m_per_px                       # для границ оруднения
# Первый слой: кровля = верхняя найденная граница (не устье), подошвы = следующие границы.
# Красные линзы (lens_y) границами слоёв не являются и уходят в колонки оруднения.

MATERIAL_NAMES_RU = {
    # Поправьте под ваши имена файлов в patterns/ (ключ — имя файла без расширения, без '#1/#2').
    'aleurite': 'Алевриты',
    'sand_mixed': 'Пески разнозернистые слабосвязанные',
    'sand_aleuritic': 'Пески разнозернистые, с прослоями алевритистых',
    'basalt_porous': 'Базальты крупнопористые, пузыристые, шлаковидные',
    'granite_leuco': 'Граниты',
    'granite_hb': 'Граниты средне-, реже мелкозернистые роговообманково-биотитовые и биотитовые',
    'weathering': 'Кора выветривания гранитов',
    'clay': 'Глины', 'gneiss': 'Гнейсы', 'diorite': 'Диориты', 'syenite': 'Сиениты',
}
IMPURITY_NAMES_RU = {   # творительный падеж после «с»
    'plant_frag': 'фрагментами растительной органики',
    'pyrite': 'пиритом',
    'wood_prints': 'отпечатками древесины',
    'vivianite': 'вивианитом',
    'organic_gray': 'гумусированной органикой',
    'Обломки древесины': 'обломками древесины',
    'торфяники': 'торфяниками',
    'Фрагменты_растительных_остатков_детрит_и_крупные_обломки_древесины': 'детритом и крупными обломками древесины',
    'сохранившиеся_отпечатки_лиственной_и_травянистной_растительности': 'отпечатками лиственной и травянистой растительности',
    'Вкрапленники пирита, мелкие стяжения, конкреции пирита, марказита': 'вкрапленниками пирита и марказита',
    'Вкрапленники, мелкие гнезда вивианита': 'вивианитом',
    'Тонкодисперсное органическое вещество (гумусированная органика)': 'гумусированной органикой',
}
_ORE_TITLE_HIGH = 'Урановые оруднения с бортовым содержанием 0.01% и более'
_ORE_TITLE_LOW = 'Урановые оруднения с бортовым содержанием менее 0.01%'


def _base_name(name):
    return str(name).split('#')[0]



def describe_layer(main, impurities, names=None, imp_names=None):
    """Формирует название основной породы с примесями."""

    names = MATERIAL_NAMES_RU if names is None else names
    imp_names = IMPURITY_NAMES_RU if imp_names is None else imp_names

    if not main:
        return 'Не определено'

    b = _base_name(main['name'])
    text = names.get(b, b.replace('_', ' '))

    # Формирование списка примесей без дубликатов.
    imps = []

    for im in impurities or []:
        base = _base_name(im['name'])
        t = imp_names.get(base, base.replace('_', ' '))

        if t not in imps:
            imps.append(t)

    return f"{text} с {', '.join(imps)}" if imps else text



def recognize_profile_text(image, ocr=None):
    """Один проход OCR по кропу профиля -> (числа для привязки, quad всех слов для маскирования)."""
    if ocr is None:
        from glypho import Glypho
        ocr = Glypho(quality='balanced')
    path = None
    if isinstance(image, np.ndarray):
        fd, path = tempfile.mkstemp(suffix='.png')
        os.close(fd)
        ok, buf = cv2.imencode('.png', image)
        buf.tofile(path)
    else:
        path = str(image)
    try:
        try:
            document = ocr.recognize(path, timeout=180)
        except TypeError as exc:
            if "timeout" not in str(exc): raise
            document = ocr.recognize(path)
    finally:
        if isinstance(image, np.ndarray):
            try:
                os.remove(path)
            except OSError:
                pass
    raw, quads = [], []
    for line in document.lines:
        units = getattr(line, 'words', None)
        units = list(units) if units else []
        if not units or not all(hasattr(u, 'quad') and hasattr(u, 'text') for u in units):
            units = [line]
        for unit in units:
            try:
                coords = [[float(q.x), float(q.y)] for q in unit.quad.points]
            except Exception:
                continue
            quads.append(coords)
            text = str(unit.text).strip().replace('−', '-').replace(',', '.')
            text = re.sub(r'^(?:№|#|скв\.?)[\s]*', '', text, flags=re.I)
            if not re.fullmatch(r'-?\d+(?:\.\d+)?', text):
                continue
            conf = getattr(unit, 'confidence', getattr(line, 'confidence', 1.0))
            raw.append({'text': text, 'coords': coords, 'confidence': float(conf if conf is not None else 1.0)})
    return raw, quads


def _bottom_is_depth(mouth, base, mode):
    if mode == 'depth':
        return True
    if mode == 'elevation':
        return False
    return base < 0.6 * mouth



def refine_well_tops(image, wells, gap=5, half=3):
    """Если стрелка устья не найдена, detect_wells берёт верх оси выше стрелки (через подписи).
    Поднимаемся по самой линии ствола (слежение по x, допуск разрыва gap px) и ставим top_y на остриё стрелки.
    От top_y зависит масштаб м/px (устье <-> забой)."""
    dark = _dark_low_sat(image, 130) > 0
    for well in wells:
        if well.get('has_arrow'):
            continue
        ty, by = int(well['top_y']), int(well['bottom_y'])
        a = (well['bottom_x'] - well['top_x']) / max(1, by - ty)
        y = ty + int(0.3 * (by - ty))
        x = well['top_x'] + a * (y - ty)
        last, last_x = y, x
        while y > 0:
            xi = int(round(x))
            seg = dark[y, max(0, xi - half):xi + half + 1]
            if seg.any():
                last, last_x = y, x = y, max(0, xi - half) + float(np.flatnonzero(seg).mean())
            elif last - y > gap:
                break
            y -= 1
        if last > ty:                       # только «срезаем» лишнее сверху; вниз не уходим дальше 0.3 длины
            well['top_y'], well['top_x'] = int(last), int(round(last_x))
            well['length_px'] = int(by - last)
    return wells


def _detect_layers_auto(crop, kept, cfg):
    """Порог «тёмного» для границ слоёв: на разрезах меньшего разрешения тонкие линии светлее (150-215 вместо <160).
    Если задан cfg.layer_dark_val — используем его; иначе берём минимальный порог, при котором в среднем >=5 границ."""
    fixed = getattr(cfg, 'layer_dark_val', None)
    cands = [fixed] if fixed is not None else [None, 185, 215]
    for dv in cands:
        res = detect_layers_borders(crop, kept, scale=cfg.layer_scale, dark_val=dv)
        counts = [len([y for y in r['all_y'] if y not in set(r['lens_y'])]) for r in res]
        if np.median(counts) >= 5:
            break
    return res, dv


def _drop_common_lines(layers, wells, tol=2):
    """Горизонтали на всю ширину листа («Гор.1100м», сетка) пересекают ВСЕ стволы на одной высоте — это не границы слоёв."""
    n = len(layers)
    if n < 3:
        return layers
    need = max(3, int(np.ceil(0.6 * n)))
    allv = [np.array([y for y in r['all_y'] if y not in set(r['lens_y'])]) for r in layers]
    for r in layers:
        lens = set(r['lens_y'])
        drop = {y for y in r['all_y'] if y not in lens and
                sum(1 for v in allv if v.size and np.abs(v - y).min() <= tol) >= need}
        if drop:
            r['all_y'] = [y for y in r['all_y'] if y not in drop]
    return layers


def _well_levels(well, labels, cfg):
    num, mouth_n, base_n = labels
    mouth, base = float(mouth_n['value']), float(base_n['value'])
    is_depth = _bottom_is_depth(mouth, base, getattr(cfg, 'bottom_label_mode', 'auto'))
    depth = base if is_depth else mouth - base
    return mouth, depth, is_depth


def fit_vertical_scale(items, cfg):
    """Единая вертикальная шкала профиля: отметка(y) = E0 - s*y.
    Точки — устья (top_y, отметка устья) и забои (bottom_y, отметка забоя) ВСЕХ скважин профиля;
    наклон — медиана попарных наклонов (Тейл–Сен), поэтому 1-2 неточно найденных забоя/устья не ломают шкалу.
    Профиль — один геологический разрез, масштаб по вертикали у всех его скважин общий.
    Для одной скважины — обычная пропорция устье↔забой."""
    pts = []
    for well, labels in items:
        mouth, depth, _ = _well_levels(well, labels, cfg)
        pts += [(float(well['top_y']), mouth), (float(well['bottom_y']), mouth - depth)]
    slopes = [(pts[i][1] - pts[j][1]) / (pts[j][0] - pts[i][0])
              for i in range(len(pts)) for j in range(i + 1, len(pts)) if abs(pts[j][0] - pts[i][0]) > 20]
    slopes = [v for v in slopes if v > 0]
    if not slopes:
        return None
    sl = float(np.median(slopes))
    e0 = float(np.median([e + sl * y for y, e in pts]))
    return e0, sl


def build_well_record(well, labels, waters, layer_res, mat_res, cfg, names=None, imp_names=None, model=None):
    """labels = (номер, устье, забой) из _associate_wells; waters = [(score, number)] голубых подписей."""
    num = labels[0]
    mouth, depth, is_depth = _well_levels(well, labels, cfg)
    ty, by = int(well['top_y']), int(well['bottom_y'])
    if model is None:
        m_per_px = depth / max(1, by - ty)
        elev = lambda y: mouth - (y - ty) * m_per_px
    else:
        e0, m_per_px = model
        elev = lambda y: e0 - m_per_px * y
    dep = lambda y: float(np.clip(mouth - elev(y), 0.0, depth))

    water = None
    if waters:
        w = float(min(waters, key=lambda t: t[0])[1]['value'])
        water = mouth - w if is_depth else w

    lens = set(int(v) for v in layer_res.get('lens_y', []))
    borders = sorted(set(int(y) for y in layer_res['all_y'] if ty + 2 < y < by - 2 and y not in lens))
    edges = [ty] + list(borders)
    if getattr(cfg, 'export_bottom_layer', False) and edges and by > edges[-1]:
        edges.append(by)
    layers = []
    for a, b in zip(edges[:-1], edges[1:]):
        cand = [iv for iv in (mat_res or []) if iv['y_start'] >= a - 2 and iv['y_end'] <= b + 2 and iv['kind'] != 'lens']
        cand = cand or [iv for iv in (mat_res or []) if min(iv['y_end'], b) - max(iv['y_start'], a) > 0]
        with_main = [iv for iv in cand if iv.get('main')]
        best = max(with_main or cand, key=lambda iv: iv['thickness']) if cand else None
        text = describe_layer(best['main'] if best else None, best['impurities'] if best else [], names, imp_names)
        layers.append(dict(y_top=a, y_bottom=b, bottom_elev=elev(b), top_elev=elev(a), description=text,
                           confident=bool(best and best.get('confident'))))
    ore_high = [(dep(a), dep(b)) for a, b in sorted(layer_res.get('lens_pairs', [])) if ty <= b and a <= by]
    return dict(number=int(round(float(num['value']))), mouth=mouth, water=water, depth=depth, m_per_px=m_per_px,
                layers=layers, ore_high=ore_high, ore_low=[])


def write_result_xlsx(records, path='result.xlsx', digits=3):
    """Число колонок слоёв и оруднений определяется по максимуму среди скважин."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    n_layers = max([len(r['layers']) for r in records] + [0])
    n_hi = max([len(r['ore_high']) for r in records] + [0])
    n_lo = max([len(r['ore_low']) for r in records] + [0])
    wb = Workbook()
    ws = wb.active
    ws.title = 'Sheet1'
    head = ['Номер скважины', 'Абсолютная отметка устья', 'Абсолютная отметка уровня подземных вод']
    for k in range(1, n_layers + 1):
        head += [f'Абсолютная отметка подошвы слоя {k}', f'Описание слоя {k}']
    ws.append(head)
    col = len(head)
    for title, n in ((_ORE_TITLE_HIGH, n_hi), (_ORE_TITLE_LOW, n_lo)):
        for _ in range(n):
            ws.cell(row=1, column=col + 1, value=title)
            ws.merge_cells(start_row=1, start_column=col + 1, end_row=1, end_column=col + 2)
            col += 2
    rnd = lambda v: None if v is None else round(float(v), digits)
    for r in records:
        row = [r['number'], rnd(r['mouth']), rnd(r['water'])]
        for k in range(n_layers):
            if k < len(r['layers']):
                row += [rnd(r['layers'][k]['bottom_elev']), r['layers'][k]['description']]
            else:
                row += [None, None]
        for key, n in (('ore_high', n_hi), ('ore_low', n_lo)):
            for k in range(n):
                row += [rnd(v) for v in r[key][k]] if k < len(r[key]) else [None, None]
        ws.append(row)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.alignment = Alignment(wrap_text=True, vertical='top')
    wb.save(str(path))
    return str(path)


def recover_profile_wells(crop, profile, scale=1.0):
    """Независимые якоря split_sheet + детектор: восстанавливает слабые стволы.
    Якоря в координатах листа, детектор в координатах кропа."""
    x0,y0,_,_ = profile.bbox
    h,w = crop.shape[:2]
    detected = detect_wells(crop, scale=scale)
    # split_sheet может разбить один ствол на несколько отрезков.
    groups = []
    tol = max(6, round(9*scale))
    for a in sorted(profile.wells, key=lambda a:a.x):
        if groups and abs(a.x-np.median([q.x for q in groups[-1]]))<=tol and all(
            abs(a.x-q.x)<=2.5 or (min(a.y1,q.y1)-max(a.y0,q.y0)<.25*min(a.y1-a.y0,q.y1-q.y0) and
            max(a.y0,q.y0)-min(a.y1,q.y1)<=max(30,.15*h)) for q in groups[-1]):
            groups[-1].append(a)
        else: groups.append([a])
    anchors=[]
    for group in groups:
        x=int(round(np.median([a.x for a in group])-x0))
        t=max(0,min(a.y0 for a in group)-y0)
        b=min(h-1,max(a.y1 for a in group)-y0-1)
        if 6 < x < w-6 and b-t>=max(30,0.12*h):
            yy=np.array([(a.y0+a.y1)*.5-y0 for a in group])
            xx=np.array([a.x-x0 for a in group])
            slope=float(np.polyfit(yy,xx,1)[0]) if len(group)>1 and np.ptp(yy)>20 else 0.
            slope=float(np.clip(slope,-MAX_TILT,MAX_TILT))
            anchors.append((x,t,b,slope))
    result=[]
    for x,t,b,slope in anchors:
        nearby=[a for a in detected if abs(a['x']-x)<=max(12,2*tol) and
                min(a['bottom_y'],b)-max(a['top_y'],t)>0.4*(b-t)]
        q=min(nearby,key=lambda a:abs(a['x']-x)) if nearby else None
        # Морфологический якорь не захватывает соседний текст так часто, как blackhat.
        if q and q.get('has_arrow') and abs(q['top_y']-t)<max(15,0.08*(b-t)):
            t=q['top_y']
        if q and q.get('has_bottom_mark') and abs(q['bottom_y']-b)<max(15,0.08*(b-t)):
            b=q['bottom_y']
        tx=int(round(x-slope*(b-t)/2));bx=int(round(x+slope*(b-t)/2))
        result.append(dict(x=x,top_x=tx,bottom_x=bx,top_y=t,bottom_y=b,length_px=b-t,
                           angle=float(np.degrees(np.arctan(slope))),has_arrow=bool(q and q.get('has_arrow')),
                           has_bottom_mark=bool(q and q.get('has_bottom_mark')),
                           _shaft_top=t,_shaft_bottom=b,source='anchor+detector' if q else 'anchor'))
    # Оставляем дополнительно уверенные геометрические кандидаты без якоря.
    for q in detected:
        if not any(abs(q['x']-a['x'])<=max(12,2*tol) for a in result):
            if q.get('has_arrow') and q.get('has_bottom_mark'):
                result.append(q)
            elif result and len(result)>1:
                r=min(result,key=lambda a:abs(a['x']-q['x']))
                if abs(q['top_y']-r['top_y'])<=max(15,.055*h) and q['length_px']>=.6*np.median([a['length_px'] for a in result]):
                    result.append(q)
    if len(anchors)==1 and not detected and w < 0.8*h: return []
    return sorted(result or detected,key=lambda q:q['x'])


def _associate_with_recovery(wells, numbers, cfg):
    assigned, waters = _associate_wells(wells,numbers,cfg)
    # Повторная привязка с увеличенным окном только для пропущенных стволов.
    used={n['id'] for v in assigned.values() for n in v}
    missing=[i for i in range(len(wells)) if i not in assigned]
    if missing:
        relaxed=dataclasses.replace(cfg,endpoint_x=max(cfg.endpoint_x,8),top_y=max(cfg.top_y,10),bottom_y=max(cfg.bottom_y,9))
        a2,w2=_associate_wells([wells[i] for i in missing],[n for n in numbers if n['id'] not in used],relaxed)
        for j,v in a2.items(): assigned[missing[j]]=v
        for j,v in w2.items(): waters[missing[j]]=v
    return assigned,waters


def _reverse_bottom_association(image, wells, numbers, cfg):
    """Ищем забой по подписи и засечке, не только по концу длинной линии.
    Возвращает новые словари геометрии; исходные кандидаты не изменяются.
    """
    wells = [dict(w) for w in wells]
    original, _ = _associate_with_recovery(wells, numbers, cfg)
    if not cfg.reverse_bottom_search:
        a, waters = _associate_with_recovery(wells, numbers, cfg)
        return wells, a, waters, {}, []
    unit = max(5., float(np.median([n['bbox'][3]-n['bbox'][1] for n in numbers]))) if numbers else 12.
    dark = _dark_low_sat(image, 175)
    h, width = dark.shape
    scale = cfg.detector_scale
    def axis(w, y):
        return w['top_x'] + np.tan(np.radians(w['angle'])) * (y-w['top_y'])
    def dx(n, x):
        return max(n['bbox'][0]-x, x-n['bbox'][2], 0)/unit
    def owner(n):
        return min(range(len(wells)), key=lambda i: (dx(n,axis(wells[i],n['y'])),abs(n['x']-axis(wells[i],n['y']))))
    # Сначала независимо закрепляем верхние пары (номер и устье).
    proposals=[]
    for i,w in enumerate(wells):
        upper=[n for n in numbers if not n['blue'] and owner(n)==i and
               dx(n,w['top_x'])<=max(5,cfg.endpoint_x) and -.65 <= (w['top_y']-n['y'])/unit <= max(7,cfg.top_y)]
        for num,mouth in product(upper,upper):
            if num['id']==mouth['id'] or not num['integer'] or num['value']<1: continue
            if num['y']>mouth['y']+.5*unit: continue
            score=sum(dx(n,w['top_x'])+.7*abs(n['y']-w['top_y'])/unit+.15*abs(n['x']-w['top_x'])/unit for n in (num,mouth))
            score+=1.4*mouth['integer']+max(0.,(num['y']-mouth['y'])/unit)*2
            if i in original and (num['id'],mouth['id'])==tuple(n['id'] for n in original[i][:2]): score-=.5
            proposals.append((score,i,num,mouth))
    upper_pairs={}; used=set()
    for _,i,num,mouth in sorted(proposals,key=lambda q:q[0]):
        ids={num['id'],mouth['id']}
        if i not in upper_pairs and not ids & used:
            upper_pairs[i]=(num,mouth); used.update(ids)
    def ticks(w,n):
        # Подпись обычно ниже или сбоку от короткой горизонтальной засечки.
        lo=max(1,int(w['top_y']+cfg.bottom_min_depth_units*unit),int(n['bbox'][1]-2.0*unit))
        hi=min(h-2,int(w['bottom_y']+max(18*scale,unit)),int(n['bbox'][3]+.6*unit))
        candidates=[]
        half=max(5,round(34*scale)); shaft_half=max(1,round(2*scale))
        for y in range(lo,hi+1):
            x=int(round(axis(w,y)))
            if not 0<=x<width: continue
            seg=_contour_segment(dark,y,x,half)
            if seg is None: continue
            a,b=seg; length=b-a+1
            if not max(6,round(7*scale))<=length<=max(12,round(30*scale)): continue
            if min(x-a,b-x)<max(2,round(2*scale)): continue
            if abs((a+b)/2-x)>max(3,4*scale): continue
            # Ствол над засечкой должен присутствовать, а под ней исчезать.
            span=max(5,round(12*scale))
            def presence(rows):
                vals=[]
                for yy in rows:
                    xx=int(round(axis(w,yy)))
                    if 0<=yy<h and 0<=xx<width:
                        vals.append(bool(dark[yy,max(0,xx-shaft_half):min(width,xx+shaft_half+1)].any()))
                return sum(vals)/len(vals) if vals else 0.
            above=presence(range(max(0,y-span),max(0,y-2)))
            below=presence(range(y+max(3,round(3*scale)),min(h,y+span+1)))
            if above<.45 or below>.60: continue
            score=abs(n['y']-y)/unit*.65 + below*1.6+(1-above)*.7
            candidates.append((score,y,x))
        return sorted(candidates)[:3]
    options={}
    for i,(num,mouth) in upper_pairs.items():
        w=wells[i]; opts=[]
        for n in numbers:
            if n['blue'] or n['id'] in used or owner(n)!=i: continue
            if n['y']<w['top_y']+cfg.bottom_min_depth_units*unit or n['y']>w['bottom_y']+max(18*scale,cfg.bottom_y*unit): continue
            if dx(n,axis(w,n['y']))>cfg.endpoint_x: continue
            _,depth,_=_well_levels(w,(num,mouth,n),cfg)
            if not np.isfinite(depth) or depth<=0: continue
            for ts,y,x in ticks(w,n):
                score=ts+dx(n,x)+.15*abs(n['x']-x)/unit+.65*n['integer']+.20*abs(y-w['bottom_y'])/max(unit,w['length_px'])
                opts.append((score,y,x,n,depth))
        options[i]=sorted(opts,key=lambda q:q[0])
    # Независимая оценка масштаба по другим скважинам с засечкой и подписью
    # около исходного геометрического конца. Не используем исправляемый ствол.
    seeds={}
    for i,opts in options.items():
        close=[q for q in opts if abs(q[1]-wells[i]['bottom_y'])<=max(5,unit)]
        if close:
            q=close[0]; seeds[i]=q[4]/max(1,q[1]-wells[i]['top_y'])
    assigned={}; diagnostics=[]
    ranked=[]
    for i,opts in options.items():
        refs=[v for j,v in seeds.items() if j!=i]
        ref=float(np.median(refs)) if refs else None
        # Несогласованные эталоны масштаба не используем как жесткий фильтр.
        if ref and len(refs)>1 and max(abs(v/ref-1) for v in refs)>.35: ref=None
        for score,y,x,n,depth in opts:
            err=abs(depth/max(1,y-wells[i]['top_y'])/ref-1) if ref else None
            if err is not None and err>cfg.bottom_scale_tolerance: continue
            ranked.append((score+(3*err if err is not None else 0),i,y,x,n,ref,err))
    for score,i,y,x,n,ref,err in sorted(ranked,key=lambda q:q[0]):
        if i in assigned or n['id'] in used: continue
        w=wells[i]; old=w['bottom_y']; num,mouth=upper_pairs[i]
        # Без независимого масштаба не выбираем неоднозначные удаленные засечки.
        alternatives=[q for q in ranked if q[1]==i and abs(q[2]-y)>max(5,unit) and q[4]['id'] not in used]
        if ref is None and abs(old-y)>2*unit and alternatives and min(q[0] for q in alternatives)-score<.65: continue
        w.update(bottom_y=int(y),bottom_x=int(x),length_px=int(y-w['top_y']),has_bottom_mark=True,_shaft_bottom=int(y))
        assigned[i]=(num,mouth,n); used.add(n['id'])
        diagnostics.append(dict(index=i,well=num['text'],old_bottom=old,new_bottom=y,scale=ref,scale_error=err,status='reverse_tick_scale' if ref else 'reverse_tick_no_scale'))
    # Сохраняем прежнее сопоставление лишь при отсутствии существенного
    # противоречия с независимым масштабом и при незанятых подписях.
    for i,labels in original.items():
        if i in assigned: continue
        pair=upper_pairs.get(i)
        if pair and tuple(n['id'] for n in pair)!=tuple(n['id'] for n in labels[:2]): continue
        own={n['id'] for n in pair} if pair else set()
        ids={n['id'] for n in labels}
        if (ids-own)&used: continue
        w=wells[i]; _,depth,_=_well_levels(w,labels,cfg)
        refs=[v for j,v in seeds.items() if j!=i]
        ref=float(np.median(refs)) if refs else None
        if depth<=0: continue
        if ref and abs(depth/max(1,w['length_px'])/ref-1)>cfg.bottom_scale_tolerance: continue
        if pair and options.get(i): continue # обратный поиск нашел противоречие
        assigned[i]=labels; used.update(ids)
        diagnostics.append(dict(index=i,well=labels[0]['text'],old_bottom=w['bottom_y'],new_bottom=w['bottom_y'],scale=ref,scale_error=None,status='legacy_endpoint'))
    partial={i:pair for i,pair in upper_pairs.items() if i not in assigned}
    waters={}
    for n in numbers:
        if not n['blue']: continue
        i=owner(n); w=wells[i]
        if i in assigned and w['top_y']-unit<=n['y']<=w['bottom_y']+unit and abs(n['x']-axis(w,n['y']))<=cfg.water_x*unit:
            waters.setdefault(i,[]).append((abs(n['x']-axis(w,n['y']))/unit,n))
    return wells,assigned,waters,partial,diagnostics


def _ocr_retry(crop, ocr, raw, quads):
    """Дополнительный OCR на увеличенном кропе; координаты обратно в исходный масштаб."""
    up=cv2.resize(crop,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
    rr,qq=recognize_profile_text(up,ocr)
    raw=list(raw); quads=list(quads)
    for item in rr:
        item=dict(item,coords=(np.asarray(item['coords'],float)/2).tolist())
        center=np.mean(item['coords'],axis=0)
        if not any(str(n['text'])==str(item['text']) and np.linalg.norm(np.mean(n['coords'],axis=0)-center)<12 for n in raw):
            raw.append(item)
    quads.extend((np.asarray(q,float)/2).tolist() for q in qq)
    return raw,quads


def process_sheet(image, out_path='result.xlsx', cfg=None, ocr=None, library=None, return_records=False, verbose=True, return_details=False):
    cfg = cfg or PipelineConfig()
    bgr = load_bgr(image)
    split = split_sheet(bgr, cfg.min_gap, cfg.row_gap, cfg.attach_gap)
    lib = library or (load_material_library(cfg) if cfg.classify_materials else None)
    records, pending, interval_diagnostics, bottom_diagnostics = [], [], [], []
    profile_details = []
    for p in profiles_sorted(split.profiles):
        x0,y0,x1,y1=p.bbox
        crop=bgr[y0:y1,x0:x1].copy()
        # Добавить контекст над/под разрезом для подписей крайних скважин.
        pad=max(20,cfg.padding)
        x0,y0,x1,y1=max(0,x0-pad),max(0,y0-pad),min(bgr.shape[1],x1+pad),min(bgr.shape[0],y1+pad)
        p=Profile(p.index,(x0,y0,x1,y1),p.wells)
        profile_details.append(dict(id=str(p.index), bbox=list(p.bbox)))
        crop=bgr[y0:y1,x0:x1].copy()
        wells=recover_profile_wells(crop,p,cfg.detector_scale)
        if not wells: continue
        raw,quads=recognize_profile_text(crop,ocr)
        numbers=_number_features(crop,raw,cfg)
        original_wells=wells
        wells,assigned,waters,partial,diag=_reverse_bottom_association(crop,original_wells,numbers,cfg)
        if cfg.retry_ocr and len(assigned)<len(wells):
            raw,quads=_ocr_retry(crop,ocr,raw,quads)
            numbers=_number_features(crop,raw,cfg)
            w2,a2,water2,p2,d2=_reverse_bottom_association(crop,original_wells,numbers,cfg)
            if (len(a2),len(p2))>(len(assigned),len(partial)):
                wells,assigned,waters,partial,diag=w2,a2,water2,p2,d2
        for d in diag:
            bottom_diagnostics.append(dict(profile=p.index,**d))
        for i,(num,mouth) in partial.items():
            records.append(dict(number=int(num['value']),mouth=float(mouth['value']),water=None,depth=None,m_per_px=None,layers=[],ore_high=[],ore_low=[],profile_id=str(p.index),well_index=int(i)))
            bottom_diagnostics.append(dict(profile=p.index,index=i,well=num['text'],old_bottom=wells[i]['bottom_y'],new_bottom=None,scale=None,scale_error=None,status='unresolved_bottom'))
        # Не выдаём неподписанный геометрический кандидат за подтвержденную скважину.
        # Но сохраняем его в диагностике, чтобы он больше не исчезал молча.
        for i,w in enumerate(wells):
            if i not in assigned:
                pending.append(dict(profile=p.index,x=int(w['x']+x0),top=int(w['top_y']+y0),bottom=int(w['bottom_y']+y0),status='OCR: не сопоставлены номер/устье/забой'))
        keep=sorted(assigned)
        if verbose: print(f'[export] профиль {p.index}: стволов {len(wells)}, с подписями {len(keep)}')
        if not keep: continue
        # Маскируем и неподписанные стволы: они могут загрязнять соседние слои.
        layers_all,dv=_detect_layers_auto(crop,wells,cfg)
        mats_all=classify_profile_materials(crop,wells,layers_all,cfg,lib,text_quads=quads) if cfg.classify_materials else [[] for _ in wells]
        kept=[wells[i] for i in keep]
        model=fit_vertical_scale([(wells[i],assigned[i]) for i in keep],cfg)
        for i in keep:
            rec=build_well_record(wells[i],assigned[i],waters.get(i,[]),layers_all[i],mats_all[i],cfg,model=model)
            rec.update(profile_id=str(p.index), well_index=int(i))
            for layer in rec['layers']:
                yy=layer['y_bottom']
                layer['source_point']=[float(_layers_axis_x(wells[i], yy)+x0), int(yy+y0)]
            records.append(rec)
            for iv in mats_all[i]:
                m=iv.get('main') or {}
                interval_diagnostics.append(dict(profile=p.index,well=rec['number'],top_px=iv['y_start'],bottom_px=iv['y_end'],
                    kind=iv['kind'],material=m.get('name',''),score=m.get('score',''),margin=m.get('margin',''),
                    confirmed=iv.get('confident',False),impurities='; '.join(q['name'] for q in iv.get('impurities',[])),
                    impurity_candidates='; '.join(f"{q['name']} ({q['score']}, n={q['count']})" for q in iv.get('impurity_candidates',[])),
                    flags='; '.join(iv.get('flags',[]))))
    records.sort(key=lambda r: (int(r['profile_id']), r['well_index']))
    write_result_xlsx(records,out_path)
    # Сохраняем существующую структуру Sheet1 для приложения, диагностика в отдельном CSV.
    import csv
    diagnostic=Path(out_path).with_name(Path(out_path).stem+'_unresolved.csv')
    with diagnostic.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['profile','x','top','bottom','status'],delimiter=';')
        writer.writeheader();writer.writerows(pending)
    with Path(out_path).with_name(Path(out_path).stem+'_materials.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['profile','well','top_px','bottom_px','kind','material','score','margin','confirmed','impurities','impurity_candidates','flags'],delimiter=';')
        writer.writeheader();writer.writerows(interval_diagnostics)
    with Path(out_path).with_name(Path(out_path).stem+'_bottoms.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['profile','index','well','old_bottom','new_bottom','scale','scale_error','status'],delimiter=';')
        writer.writeheader();writer.writerows(bottom_diagnostics)
    if verbose: print(f'[export] скважин: {len(records)}, неподписанных кандидатов: {len(pending)} -> {out_path}')
    if return_details:
        return dict(records=records, profiles=profile_details, pending=pending, bottoms=bottom_diagnostics, materials=interval_diagnostics)
    return records if return_records else str(out_path)


# ----------------------------------------------------------------------
# Оценка качества извлечения (формулы для ТЗ)
# ----------------------------------------------------------------------
# Q_sym  = 1 - sum_i Lev(s_i^pred, s_i^true) / sum_i len(s_i^true)
#          по всем числовым полям (номер, устье, УГВ, подошвы слоёв, границы оруднения), строки
#          с 2 знаками после запятой; пропущенное поле считается полностью неверным.
# Q_lith = sum_w #{k : desc_pred[w,k] == desc_true[w,k]} / sum_w max(N_true[w], N_pred[w])
#          (слой засчитан, если совпал и номер по порядку, и описание; лишние/пропущенные слои — ошибки).
# Итог:  Q = 0.5 * Q_sym + 0.5 * Q_lith  (критерии: Q_sym >= 0.98, Q_lith >= 0.95).

def _lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def evaluate_result(pred_xlsx, true_xlsx):
    from openpyxl import load_workbook
    def read(p):
        ws = load_workbook(p, data_only=True).active
        rows = list(ws.iter_rows(values_only=True))
        out = {}
        for r in rows[1:]:
            if r and r[0] is not None:
                out[int(r[0])] = r
        return out
    P, T = read(pred_xlsx), read(true_xlsx)
    err = tot = ok = den = 0
    fmt = lambda v: '' if v is None else f'{float(v):.2f}'
    for num, tr in T.items():
        pr = P.get(num, ())
        n = max(len(tr), len(pr))
        for c in range(n):
            tv = tr[c] if c < len(tr) else None
            pv = pr[c] if c < len(pr) else None
            is_text = isinstance(tv, str) or isinstance(pv, str)
            if is_text:
                if tv is not None or pv is not None:
                    den += 1
                    ok += (tv == pv)
            else:
                st = fmt(tv)
                if st or fmt(pv):
                    tot += max(len(st), 1)
                    err += min(_lev(fmt(pv), st), max(len(st), 1)) if st else len(fmt(pv))
    for num in P:
        if num not in T:
            den += sum(1 for v in P[num] if isinstance(v, str))
    q_sym = 1 - err / max(1, tot)
    q_lith = ok / max(1, den)
    return dict(Q_sym=q_sym, Q_lith=q_lith, Q=0.5 * q_sym + 0.5 * q_lith)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='Разрез -> result.xlsx')
    ap.add_argument('image', nargs='?')
    ap.add_argument('-o', '--out', default='result.xlsx')
    ap.add_argument('--scale-hint', type=float, default=None)
    a = ap.parse_args(argv)
    img = a.image
    if not img:
        from tkinter import Tk, filedialog
        Tk().withdraw()
        img = filedialog.askopenfilename(title='Выберите изображение разреза',
                                         filetypes=[('Изображения', '*.png *.jpg *.jpeg *.bmp *.tif *.tiff')])
        if not img:
            return
    cfg = PipelineConfig(material_scale_hint=a.scale_hint)
    process_sheet(img, a.out, cfg)


if __name__ == '__main__':
    main()
