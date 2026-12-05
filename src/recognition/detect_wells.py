import os
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

from pathlib import Path
import cv2
import numpy as np


# Параметры рассчитаны на чертежи с тонкими вертикальными/слегка наклонными
# скважинами. Все геометрические параметры масштабируются относительно H.
MIN_SHAFT_FRAC = 0.18
MAX_TILT = 0.12                 # |dx/dy|, примерно 6.8 градуса
MERGE_X = 10                    # объединение кандидатов одной скважины
MIN_LINE_SUPPORT = 0.16
DARK_THR = 145
MAX_SAT = 115


def _gray(image):
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _dark_mask(image, thr=DARK_THR):
    """Маска тёмных малонасыщенных линий; цветные геологические кривые подавляются."""
    gray = _gray(image)
    if image.ndim == 3:
        sat = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
        m = (gray < thr) & (sat < MAX_SAT)
    else:
        m = gray < thr
    return (m.astype(np.uint8) * 255)


def _adaptive_masks(image):
    """Несколько локальных порогов: устойчивее к фону и неодинаковой толщине линий."""
    g = _gray(image)
    masks = []
    for block, c in ((31, 7), (51, 9), (71, 11)):
        block = min(block, (min(g.shape) // 2) * 2 - 1)
        block = max(15, block | 1)
        m = cv2.adaptiveThreshold(
            g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, block, c
        )
        # Цветные элементы не должны становиться кандидатами на ствол.
        if image.ndim == 3:
            sat = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
            m[sat > 145] = 0
        masks.append(m)
    return masks


def _line_candidates(image, scale=1.0):
    """
    Поиск скважин по вертикальному black-hat отклику.

    В отличие от HoughLinesP, который принимал отдельные геологические
    штрихи за стволы, здесь сначала ищется устойчивый вертикальный тёмный
    след, затем проверяется его непрерывность и положение относительно
    верхней части разреза. Один пик столбцового профиля = один кандидат.
    """
    h, w = image.shape[:2]
    gray = _gray(image)

    # Black-hat выделяет тёмные узкие линии на более светлом фоне.
    kh = max(31, int(round(h * 0.18)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, kh))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    # Небольшое усреднение подавляет одиночные штрихи/текст.
    profile = blackhat.astype(np.float32).mean(axis=0)
    profile = cv2.GaussianBlur(profile.reshape(1, -1), (1, 9), 0).ravel()

    # Локальные максимумы. Расстояние между настоящими скважинами на этих
    # разрезах значительно больше 30 px; близкие пики объединяются ниже.
    peak_thr = max(22.0, float(np.percentile(profile, 97)) * 0.48)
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
    top_limit = int(round(h * 0.25))

    for xp in peaks:
        # Для каждой строки берём максимальный black-hat отклик в узкой
        # окрестности предполагаемой оси.
        yvals = np.arange(h)
        response = np.zeros(h, dtype=np.float32)
        x_at_y = np.full(h, float(xp), dtype=np.float32)
        for y in range(h):
            x0, x1 = max(0, xp - radius), min(w, xp + radius + 1)
            row = blackhat[y, x0:x1]
            if row.size:
                j = int(np.argmax(row))
                response[y] = float(row[j])
                x_at_y[y] = float(x0 + j)

        # Порог по отклику: достаточно мягкий для тонких скважин,
        # но отсекает большую часть точечной геологической штриховки.
        row_thr = max(9.0, float(np.percentile(response, 90)) * 0.22)
        active = response >= row_thr

        # Заполняем только короткие пропуски (до 7 px).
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

        # Сначала выбираем самый длинный вертикальный след, а не объединяем
        # отдельные горизонтальные геологические штрихи в одну "скважину".
        groups = [g for g in groups if g[1] - g[0] + 1 >= min_len]
        if not groups:
            continue
        y0, y1 = max(groups, key=lambda g: g[1] - g[0])
        if y0 > top_limit:
            continue

        # Уточняем ось по максимумам black-hat на выбранном интервале.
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
            "score": float(response[y0:y1+1].mean() * (y1-y0+1)),
            "source": "blackhat"
        })

    # Дедупликация по положению оси на верхнем уровне разреза.
    # Интервалы могут частично не пересекаться из-за разрывов, поэтому
    # сравниваем прямые в одной общей точке, а не только их y-интервалы.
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
    """Уточняет ось по тёмным пикселям в полосе вокруг предварительной прямой."""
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
            # Среднее центральной группы, а не всех пикселей строки.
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

    # Находим фактический диапазон поддержки вдоль оси.
    ys = np.arange(h)
    xs = np.rint(a * ys + b).astype(int)
    valid = (xs >= 0) & (xs < w)
    hit = np.zeros(h, bool)
    for dx in (-2, -1, 0, 1, 2):
        xx = xs + dx
        ok = valid & (xx >= 0) & (xx < w)
        hit[ok] |= dark[ys[ok], xx[ok]]

    # Закрываем короткие пробелы, но не соединяем далёкие объекты.
    v = hit.astype(np.uint8)[None, :]
    v = cv2.morphologyEx(
        v, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(5*scale)), 1))
    )[0] if False else hit  # вертикальное закрытие ниже, без транспонирования

    # Интервалы активных строк с допустимыми пропусками.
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
    # Оставляем компоненты, пересекающие исходный диапазон кандидата.
    relevant = [g for g in groups if g[1] >= candidate["y0"]-10 and
                g[0] <= candidate["y1"]+10 and g[1]-g[0] >= 8]
    if relevant:
        top, bottom = relevant[0][0], relevant[-1][1]
    else:
        top, bottom = candidate["y0"], candidate["y1"]
    return a, b, int(top), int(bottom)


def _find_arrow(gray, a, b, top, scale=1.0):
    """Ищет вершину устьевого треугольника по расширению его контура.

    Идём от подтверждённого верха ствола вверх, а затем проверяем профиль
    ширины: узкая вершина -> расширяющиеся стороны -> основание. Это менее
    чувствительно к конкретному размеру пиксельного шаблона.
    """
    h, w = gray.shape
    # Чёрно-серая малонасыщенная маска передаётся через gray; здесь берём
    # достаточно тёмный порог, чтобы не захватывать фоновые геологические линии.
    dark = gray < 125
    half = max(5, int(round(10 * scale)))
    rise = max(20, int(round(42 * scale)))
    gap = max(2, int(round(4 * scale)))

    # Верхняя точка треугольника ищется выше начала ствола.
    apex = None
    empty = 0
    for y in range(min(h - 1, top + int(2 * scale)), max(-1, top - rise - 1), -1):
        xc = int(round(a * y + b))
        x0, x1 = max(0, xc - half), min(w, xc + half + 1)
        if dark[y, x0:x1].any():
            apex = y
            empty = 0
        else:
            empty += 1
            if empty > gap:
                break
    if apex is None:
        return None

    # Измеряем ширину тёмного контура в каждом ряду ниже вершины.
    n_rows = max(12, int(round(34 * scale)))
    widths = []
    for y in range(apex, min(h, apex + n_rows)):
        xc = int(round(a * y + b))
        x0, x1 = max(0, xc - int(16 * scale)), min(w, xc + int(16 * scale) + 1)
        cols = np.flatnonzero(dark[y, x0:x1])
        widths.append(0 if len(cols) == 0 else int(cols.max() - cols.min() + 1))
    if len(widths) < 8:
        return None

    # Вершина должна быть узкой, основание шире, а ширина должна
    # увеличиваться к низу. Пропуски в контуре допускаются.
    tip_w = max(widths[:3])
    base_k = int(np.argmax(widths))
    base_w = widths[base_k]
    h_tri = base_k
    mid_w = widths[max(1, base_k // 2)] if base_k else 0
    if not (
        tip_w <= max(5, int(round(7 * scale)))
        and max(8, int(round(8 * scale))) <= base_w <= max(24, int(round(25 * scale)))
        and max(6, int(round(7 * scale))) <= h_tri <= max(30, int(round(30 * scale)))
        and mid_w >= tip_w
        and mid_w <= base_w + 2
        and abs((apex + base_k) - top) <= max(28, int(round(30 * scale)))
    ):
        return None

    return int(apex), int(round(a * apex + b))


def _find_tick(gray, a, b, bottom, scale=1.0):
    """Ищет короткую горизонтальную черту, пересекающую конец ствола."""
    h, w = gray.shape
    dark = gray < 150
    min_len = max(6, int(round(7 * scale)))
    max_len = max(min_len + 2, int(round(28 * scale)))
    radius = max(8, int(round(20 * scale)))
    candidates = []

    for y in range(max(0, bottom - radius), min(h, bottom + radius + 1)):
        xc = float(a * y + b)
        xi = int(round(xc))
        x0 = max(0, xi - max_len)
        x1 = min(w, xi + max_len + 1)
        row = dark[y, x0:x1]
        local = xi - x0
        seeds = [q for q in (local - 1, local, local + 1)
                 if 0 <= q < len(row) and row[q]]
        if not seeds:
            continue
        seed = min(seeds, key=lambda q: abs((x0 + q) - xc))
        left = right = seed
        while left > 0 and row[left - 1]:
            left -= 1
        while right + 1 < len(row) and row[right + 1]:
            right += 1
        length = right - left + 1
        line_left, line_right = x0 + left, x0 + right
        center = (line_left + line_right) / 2.0
        center_error = abs(center - xc)
        if not (min_len <= length <= max_len):
            continue
        if center_error > max(2.5, 2.5 * scale):
            continue
        if (xi - line_left) < 2 * scale or (line_right - xi) < 2 * scale:
            continue
        score = abs(y - bottom) + 0.35 * center_error - 0.03 * length
        candidates.append((score, y, center))

    if not candidates:
        return None
    _, y, x = min(candidates, key=lambda q: q[0])
    return int(y), int(round(x))


def detect_wells(image, debug=False, scale=1.0, image_name=''):
    """
    Распознаёт скважины на геологическом разрезе.

    Возвращаемый формат сохранён:
      x, top_x, bottom_x, top_y, bottom_y, length_px, angle,
      has_arrow, has_bottom_mark.

    При debug=True возвращает (wells, debug_img) и сохраняет:
      <project_root>/debug_data/<image_name>debug_wells_result.png
    """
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

    # --- ФИЛЬТР 1: отступ от границ листа ---
    # Реальные скважины никогда не стоят вплотную к рамке листа; ложные
    # срабатывания на границе (как #1 на профиле 585) дают x в пределах
    # нескольких десятков пикселей от края. Порог — 1.8% ширины, но не
    # меньше 25 px, чтобы не отсечь реальные скважины на узких разрезах.
    border = max(25, int(round(0.018 * w)))

    wells = []
    for c in candidates:
        a, b, shaft_top, shaft_bottom = _refine_axis(image, c, scale)
        if shaft_bottom - shaft_top < max(30, int(h*MIN_SHAFT_FRAC)):
            continue

        arrow = _find_arrow(gray, a, b, shaft_top, scale)
        tick = _find_tick(gray, a, b, shaft_bottom, scale)

        # Не отбрасываем подтверждённый ствол, если маркеры не удалось
        # выделить из-за качества скана, пересечения с разрезом или толщины линии.
        # Концы в таком случае задаются границами устойчивого вертикального следа.

        # Устье берём только при достаточном совпадении с геометрией
        # треугольника. Иначе оставляем начало подтверждённого ствола.
        if arrow is not None:
            top_y, top_x = arrow
        else:
            top_y = int(shaft_top)
            top_x = int(round(a * top_y + b))

        if tick is not None:
            bottom_y, bottom_x = tick
        else:
            bottom_y = shaft_bottom
            bottom_x = int(round(a*bottom_y+b))

        if bottom_y <= top_y:
            continue

        x_center = int(round((top_x+bottom_x)/2))

        # --- ФИЛЬТР 1 (продолжение): скважина у края листа ---
        if x_center < border or x_center > w - border:
            continue

        wells.append({
            "x": x_center,
            "top_x": int(top_x),
            "bottom_x": int(bottom_x),
            "top_y": int(top_y),
            "bottom_y": int(bottom_y),
            "length_px": int(bottom_y-top_y),
            "angle": float(np.degrees(np.arctan(a))),
            "has_arrow": arrow is not None,
            "has_bottom_mark": tick is not None,
        })

    # --- ФИЛЬТР 2: дедупликация близких скважин, оставляем более длинную ---
    # Дубликаты (как #3 рядом с #2) возникают из-за соседних вертикальных
    # обозначений (каротажные кривые, границы), которые стоят в 20-50 px от
    # реального ствола. Между РЕАЛЬНЫМИ скважинами расстояние на порядок
    # больше, поэтому окно в ~2% ширины безопасно схлопывает дубликаты,
    # не сливая соседние скважины.
    dedup_dist = max(30, int(round(0.02 * w)))
    wells.sort(key=lambda q: q["x"])
    deduped = []
    for well in wells:
        dup_idx = None
        for j, kept in enumerate(deduped):
            if abs(well["x"] - kept["x"]) < dedup_dist:
                dup_idx = j
                break
        if dup_idx is None:
            deduped.append(well)
        else:
            # Оставляем ту, что длиннее (реальный ствол всегда длиннее
            # ложной соседней линии).
            if well["length_px"] > deduped[dup_idx]["length_px"]:
                deduped[dup_idx] = well
    wells = deduped

    wells.sort(key=lambda q: q["x"])
    print(f"Итого найдено скважин: {len(wells)}")

    if debug:
        for i, well in enumerate(wells):
            col_top = (0, 255, 0) if well["has_arrow"] else (0, 165, 255)
            col_bot = (0, 0, 255) if well["has_bottom_mark"] else (0, 165, 255)
            cv2.line(debug_img, (well["top_x"], well["top_y"]),
                     (well["bottom_x"], well["bottom_y"]), (0, 255, 255), 1)
            cv2.circle(debug_img, (well["top_x"], well["top_y"]), 6, col_top, 2)
            cv2.line(debug_img, (well["top_x"]-15, well["top_y"]),
                     (well["top_x"]+15, well["top_y"]), col_top, 1)
            cv2.circle(debug_img, (well["bottom_x"], well["bottom_y"]), 6, col_bot, 2)
            cv2.line(debug_img, (well["bottom_x"]-15, well["bottom_y"]),
                     (well["bottom_x"]+15, well["bottom_y"]), col_bot, 1)
            cv2.putText(debug_img, f"#{i+1}",
                        (well["x"]+20, (well["top_y"]+well["bottom_y"])//2),
                        cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 0, 0), 2)

        cv2.imwrite(str(debug_dir / f"{image_name}debug_wells_result.png"), debug_img)
        print(f"Отладочные изображения сохранены в: {debug_dir}")

    return wells if not debug else (wells, debug_img)