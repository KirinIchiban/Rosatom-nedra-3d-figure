import os
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

from pathlib import Path
import cv2
import numpy as np


# ============================================================
#  ПАРАМЕТРЫ
# ============================================================
BAND = 3
LINE_LEN = 25
ANGLES = (-35, -28, -21, -14, -7, 0, 7, 14, 21, 28, 35)
MIN_SPAN = 70

# --- линзы ---
LENS_BAND = 8
LENS_GAP = 1
LENS_TOL = 1
LENS_MIN_WIDE = 24   # красная область должна быть широкой (линза-линия)...
LENS_MIN_TALL = 10   # ...или высокой (вертикальный бар); точка не проходит

# --- ТОЧНЫЙ красный (против оранжевых точек) ---
RED_HUE_MAX = 10     # OpenCV hue: красный = 0..10 и 170..179 (оранжевый 14-25 отсекается)
RED_HUE_MIN = 170
RED_SAT = 120
RED_VAL = 60
RED_G_RATIO = 0.45   # G < 0.45*R  (у оранжевого G/R ~0.55-0.6 -> не проходит)
RED_B_RATIO = 0.60   # B < 0.60*R

DARK_VAL = 160
DARK_SAT = 110


def _gray(image):
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _hsv(image):
    bgr = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)


def _line_kernel(length, angle_deg):
    rad = np.deg2rad(angle_deg)
    dx = int(round(np.cos(rad) * (length - 1) / 2))
    dy = int(round(np.sin(rad) * (length - 1) / 2))
    size = 2 * max(abs(dx), abs(dy)) + 1
    k = np.zeros((size, size), np.uint8)
    c = size // 2
    cv2.line(k, (c - dx, c - dy), (c + dx, c + dy), 1, 1)
    return k


def _long_lines(mask, length, angles=ANGLES):
    out = np.zeros_like(mask)
    for ang in angles:
        k = _line_kernel(length, ang)
        out = cv2.bitwise_or(out, cv2.morphologyEx(mask, cv2.MORPH_OPEN, k))
    return out


def _red_mask(image):
    """
    Строго красный: узкий hue + низкие G/B относительно R.
    Оранжевые точки (hue 14-25, G/R ~0.55) и лососевая заливка не проходят.
    """
    bgr = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    B, G, R = (bgr[:, :, i].astype(np.int32) for i in range(3))

    hue_ok = (h <= RED_HUE_MAX) | (h >= RED_HUE_MIN)
    rgb_ok = (R > RED_VAL) & (G < RED_G_RATIO * R) & (B < RED_B_RATIO * R)
    red = hue_ok & (s > RED_SAT) & rgb_ok
    return (red.astype(np.uint8)) * 255


def _masks(image):
    hsv = _hsv(image)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    dark = ((v < DARK_VAL) & (s < DARK_SAT)).astype(np.uint8) * 255
    return dark, _red_mask(image)


def _axis_x(well, y):
    ty, tx = well["top_y"], well["top_x"]
    by, bx = well["bottom_y"], well["bottom_x"]
    if by == ty:
        return float(tx)
    return tx + (bx - tx) * (y - ty) / (by - ty)


def _runs(active, y_lo, y_hi, gap=2):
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


def _span_ok(boundary, y, xc, w):
    win = boundary[max(0, y - 2):y + 3, :] > 0
    cols = np.flatnonzero(win.any(axis=0))
    if len(cols) == 0:
        return False
    left = cols[cols < xc - 3]
    right = cols[cols > xc + 3]
    if len(left) == 0 or len(right) == 0:
        return False
    return (int(cols.max()) - int(cols.min())) >= MIN_SPAN


def _dedup_sorted(vals, tol=3):
    vals = sorted(int(v) for v in vals)
    out = []
    for v in vals:
        if not out or v - out[-1] > tol:
            out.append(v)
    return out


def _detect_lens_intervals(red, well, h, w, scale=1.0):
    """
    Красные области вдоль ствола -> верхняя и нижняя точки каждой.
    Дополнительно отбрасывает мелкие точки (не широкие и не высокие).
    """
    ty, by = well["top_y"], well["bottom_y"]
    band = max(3, int(round(LENS_BAND * scale)))
    gap = max(0, int(round(LENS_GAP * scale)))

    active = np.zeros(h, dtype=bool)
    for y in range(ty, by + 1):
        xc = int(round(_axis_x(well, y)))
        x0, x1 = max(0, xc - band), min(w, xc + band + 1)
        if red[y, x0:x1].any():
            active[y] = True

    lens_y = []
    for (r0, r1) in _runs(active, ty, by, gap=gap):
        thick = r1 - r0 + 1
        xc = int(round(_axis_x(well, (r0 + r1) // 2)))
        wx0, wx1 = max(0, xc - 60), min(w, xc + 61)
        cols = np.flatnonzero(red[r0:r1 + 1, wx0:wx1].any(axis=0))
        wide = (int(cols.max()) - int(cols.min())) if len(cols) else 0
        # линза-линия широкая, вертикальный бар высокий; точка — ни то ни другое
        if wide < LENS_MIN_WIDE and thick < LENS_MIN_TALL:
            continue
        lens_y.append(r0)
        lens_y.append(r1)
    return _dedup_sorted(lens_y, tol=LENS_TOL)


def detect_layers_borders(image, wells, debug=False, scale=1.0, image_name=''):
    if image is None:
        raise ValueError("image is None")
    h, w = image.shape[:2]

    dark, red = _masks(image)
    layer_lines = _long_lines(dark, max(15, int(round(LINE_LEN * scale))))

    project_root = Path(__file__).resolve().parent.parent.parent
    debug_dir = project_root / "debug_data"
    # if debug:
    #     debug_dir.mkdir(parents=True, exist_ok=True)
    #     cv2.imwrite(str(debug_dir / f"{image_name}debug_layerlines.png"), layer_lines)
    #     cv2.imwrite(str(debug_dir / f"{image_name}debug_red.png"), red)

    results = []
    dbg = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    for wi, well in enumerate(wells):
        ty, by = well["top_y"], well["bottom_y"]

        layer_y = []
        active = np.zeros(h, dtype=bool)
        for y in range(ty, by + 1):
            xc = int(round(_axis_x(well, y)))
            x0, x1 = max(0, xc - BAND), min(w, xc + BAND + 1)
            if layer_lines[y, x0:x1].any():
                active[y] = True
        for (r0, r1) in _runs(active, ty, by):
            yc = (r0 + r1) // 2
            xc = int(round(_axis_x(well, yc)))
            if _span_ok(layer_lines, yc, xc, w):
                layer_y.append(yc)

        lens_y = _detect_lens_intervals(red, well, h, w, scale)

        all_y = _dedup_sorted(layer_y + lens_y)
        lens_only = _dedup_sorted(lens_y, tol=LENS_TOL)

        results.append({
            "well_index": wi,
            "all_borders": [int(y - ty) for y in all_y],
            "lens_borders": [int(y - ty) for y in lens_only],
            "all_y": all_y,
            "lens_y": lens_only,
        })

        if debug:
            cv2.line(dbg, (well["top_x"], ty), (well["bottom_x"], by), (255, 255, 0), 1)
            for y in all_y:
                xc = int(round(_axis_x(well, y)))
                col = (0, 0, 255) if y in lens_only else (0, 200, 0)
                cv2.line(dbg, (xc - 14, y), (xc + 14, y), col, 2)

    if debug:
        cv2.imwrite(str(debug_dir / f"{image_name}debug_borders.png"), dbg)
        for wi, well in enumerate(wells):
            _band_debug(image, well, wi, results[wi], debug_dir, image_name)
        print(f"Отладка границ сохранена в: {debug_dir}")

    return results


def _band_debug(image, well, wi, res, debug_dir, image_name):
    h, w = image.shape[:2]
    ty, by = well["top_y"], well["bottom_y"]
    pad = 60
    xs = [int(round(_axis_x(well, y))) for y in range(ty, by + 1)]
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