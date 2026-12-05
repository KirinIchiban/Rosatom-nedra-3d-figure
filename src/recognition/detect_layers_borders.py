import os
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

from pathlib import Path
import cv2
import numpy as np


# ============================================================
#  ПАРАМЕТРЫ
# ============================================================
BAND = 3          # полуширина полосы вдоль оси скважины, px
LINE_LEN = 25     # длина линейного ядра: длиннее любого символа штриховки,
                  #   но короче реальной границы. Главный параметр.
ANGLES = (-35, -28, -21, -14, -7, 0, 7, 14, 21, 28, 35)  # наклоны границ, град.
MIN_SPAN = 70     # минимальный горизонтальный размах линии вокруг оси, px
RED_LEN = 18      # ядро для красных контуров линз (они могут быть короче)

DARK_VAL = 160
DARK_SAT = 110
RED_SAT = 90
RED_VAL = 70


def _gray(image):
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _hsv(image):
    bgr = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)


def _line_kernel(length, angle_deg):
    """Линейное ядро заданной длины под углом к горизонтали."""
    rad = np.deg2rad(angle_deg)
    dx = int(round(np.cos(rad) * (length - 1) / 2))
    dy = int(round(np.sin(rad) * (length - 1) / 2))
    size = 2 * max(abs(dx), abs(dy)) + 1
    k = np.zeros((size, size), np.uint8)
    c = size // 2
    cv2.line(k, (c - dx, c - dy), (c + dx, c + dy), 1, 1)
    return k


def _long_lines(mask, length, angles=ANGLES):
    """
    Открытие длинными линейными ядрами под набором углов.
    Оставляет только протяжённые линии (границы), стирая штриховку,
    символы, текст и вертикальную ось скважины.
    """
    out = np.zeros_like(mask)
    for ang in angles:
        k = _line_kernel(length, ang)
        out = cv2.bitwise_or(out, cv2.morphologyEx(mask, cv2.MORPH_OPEN, k))
    return out


def _masks(image):
    gray = _gray(image)
    hsv = _hsv(image)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    dark = ((v < DARK_VAL) & (s < DARK_SAT)).astype(np.uint8) * 255

    red_hue = ((h <= 16) | (h >= 160))
    red = (red_hue & (s > RED_SAT) & (v > RED_VAL)).astype(np.uint8) * 255
    return dark, red


def _axis_x(well, y):
    ty, tx = well["top_y"], well["top_x"]
    by, bx = well["bottom_y"], well["bottom_x"]
    if by == ty:
        return float(tx)
    return tx + (bx - tx) * (y - ty) / (by - ty)


def _runs(active, y_lo, y_hi, gap=2):
    """Группирует активные строки в сегменты с допуском коротких пропусков."""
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
    """Линия должна простираться далеко влево и вправо от оси (не локальный шум)."""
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


def detect_layers_borders(image, wells, debug=False, scale=1.0, image_name=''):
    """
    Для каждой скважины находит пересечения границ слоёв (чёрно-серые) и
    границ урановых линз (красные) вдоль ствола.

    Returns: list[dict] с полями
        well_index, all_borders, lens_borders, all_y, lens_y
    (расстояния в px от устья, по возрастанию).
    """
    if image is None:
        raise ValueError("image is None")
    h, w = image.shape[:2]

    dark, red = _masks(image)

    # Границы слоёв = длинные тёмные линии
    layer_lines = _long_lines(dark, max(15, int(round(LINE_LEN * scale))))

    # Границы линз = контур красной области (включая заливку), затем длинные линии
    red_outline = cv2.morphologyEx(
        red, cv2.MORPH_GRADIENT,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    )
    lens_lines = _long_lines(red_outline, max(12, int(round(RED_LEN * scale))))

    project_root = Path(__file__).resolve().parent.parent.parent
    debug_dir = project_root / "debug_data"
    if debug:
        debug_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_dir / f"{image_name}debug_layerlines.png"), layer_lines)
        cv2.imwrite(str(debug_dir / f"{image_name}debug_lenslines.png"), lens_lines)

    results = []
    dbg = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    for wi, well in enumerate(wells):
        ty, by = well["top_y"], well["bottom_y"]
        layer_y, lens_y = [], []

        for boundary, is_lens in ((layer_lines, False), (lens_lines, True)):
            active = np.zeros(h, dtype=bool)
            for y in range(ty, by + 1):
                xc = int(round(_axis_x(well, y)))
                x0, x1 = max(0, xc - BAND), min(w, xc + BAND + 1)
                if boundary[y, x0:x1].any():
                    active[y] = True
            for (r0, r1) in _runs(active, ty, by):
                yc = (r0 + r1) // 2
                xc = int(round(_axis_x(well, yc)))
                if not _span_ok(boundary, yc, xc, w):
                    continue
                (lens_y if is_lens else layer_y).append(yc)

        all_y = _dedup_sorted(layer_y + lens_y)
        lens_only = _dedup_sorted(lens_y)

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
    cv2.imwrite(str(debug_dir / f"{image_name}debug_band_{wi}.png"), band)