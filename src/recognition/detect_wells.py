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