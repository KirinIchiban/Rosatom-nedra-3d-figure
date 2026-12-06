# -*- coding: utf-8 -*-
"""3D-блоковая модель по таблице result.xlsx: сплошной срез без пустот.

Слои коррелируются в глобальную колонку горизонтов H0..HM; соседние слои делят
общие поверхности, пропуски схлопываются в нулевую мощность => разрез сплошной.
Цвета слоёв — бледные; поверх на фронтальном срезе рисуется текстура породы,
взятая из файлов patterns/ (имя файла = название породы).
УГВ — мягкая линия только между скважинами с данными; линзы — неоновые плиты.

pip install plotly openpyxl numpy opencv-python
python build_3d_model.py result.xlsx --out model_3d.html --patterns patterns
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import plotly.graph_objects as go
from openpyxl import load_workbook

# ---------------------------------------------------------------- палитра
ROCK_KEYWORD_COLORS = [
    # --- пески: жёлто-янтарное семейство ---
    ('пески алевритистые',            '#f6c46b'),
    ('пески глинистые',               '#e8ae4f'),
    ('пески дресвянистые',            '#d8933c'),
    ('пески мелкозернистые',          '#ffe9a0'),
    ('пески разнозернистые',          '#ffd75e'),
    # --- метаморфизованные осадочные: глубокий зелёный / чистый золотой ---
    ('метаморфизованные алевриты',    '#239b56'),
    ('метаморфизованные песчаники',   '#d4ac0d'),
    # --- туфы: розово-сиренево-кремовое семейство ---
    ('туфоалевриты',                  '#fdebd0'),
    ('туфопески',                     '#fad7a0'),
    ('туфы разнообломочные',          '#c39bd3'),
    ('пепловые туфы',                 '#f48fb1'),
    # --- вулканические: сине-стальные и бирюза ---
    ('базальты крупнопористые',       '#34495e'),
    ('базальты плотные',              '#1b2631'),
    ('базальты (мезозойские',         '#5d6d7e'),
    ('вулканические стекла',          '#48c9b0'),
    # --- грубообломочные: чистые оранжево-рустые ---
    ('галечно-гравийные',             '#e67e22'),
    ('галечники',                     '#d35400'),
    ('щебнисто-дресвянистые',         '#a04000'),
    ('уплотненные глинисто-дресвянистые', '#935116'),
    # --- коры выветривания: охристые без серого подтона ---
    ('дресвяно-щебнистая кора',       '#8e5a12'),
    ('коры выветривания по кристаллическим', '#c88a2e'),
    ('кора выветривания',             '#b9770e'),
    # --- карбонаты: циан и лёд ---
    ('известняки доломитизированные', '#45d0e8'),
    ('известняки мраморизованные',    '#bdf1f9'),
    # --- метаморфические: индиго, коралл, слива ---
    ('кристаллические сланцы',        '#5c6bc0'),
    ('гнейсы',                        '#ec7063'),
    ('дайки',                         '#af7ac5'),
    # --- интрузивные: розово-персиковое семейство ---
    ('граниты роговообманково-биотитовые', '#f1948a'),
    ('граниты средне-крупнозернистые', '#fadbd8'),
    ('гранодиорит',                   '#f0b27a'),
    ('диориты',                       '#148f77'),
    ('сиениты',                       '#cd6155'),
    # --- общие ключи ---
    ('алевриты',                      '#7dceA0'.lower()),
    ('пески',                         '#ffd75e'),
    ('глины',                         '#4a7de2'),
    ('базальты',                      '#34495e'),
    ('граниты',                       '#f1948a'),
    ('известняки',                    '#45d0e8'),
    ('туфы',                          '#f48fb1'),
]
FALLBACK = ['#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#8c564b',
            '#7f7f7f', '#bcbd22', '#17becf', '#aec7e8', '#ffbb78',
            '#c5b0d5', '#c49c94']
ORE_HIGH_COLOR = '#cc0000'
ORE_LOW_COLOR = '#00ff66'
WATER_COLOR = '#2f86c5'
WATER_LABEL_COLOR = '#1f6da8'
TEXTURE_INK_COLOR = '#3d3d3d'   # цвет штрихов текстуры
PALE_MIX = 0.7         # 0 = насыщенный, 1 = белый
GAP_PENALTY = -0.60


def _norm_desc(s: str) -> str:
    return re.sub(r'\s+', ' ', str(s).strip().lower().replace('ё', 'е'))


def rock_color(desc: str, cache: dict) -> str:
    n = _norm_desc(desc)
    for key, col in ROCK_KEYWORD_COLORS:
        if key in n:
            return col
    if desc not in cache:
        cache[desc] = FALLBACK[len(cache) % len(FALLBACK)]
    return cache[desc]


def _pale(hexcolor: str, mix: float = PALE_MIX) -> str:
    c = hexcolor.lstrip('#')
    r, g, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
    r = int(r + (255 - r) * mix); g = int(g + (255 - g) * mix); b = int(b + (255 - b) * mix)
    return f'#{r:02x}{g:02x}{b:02x}'


def _shadow_for(color: str) -> str:
    c = color.lstrip('#')
    r, g, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
    return '#111111' if (0.299 * r + 0.587 * g + 0.114 * b) > 140 else '#ffffff'


# ---------------------------------------------------------------- текстуры из patterns/
def _walk_skeleton(sk: np.ndarray):
    """Жадный обход скелета: список полилиний (списки (y,x))."""
    pts = set(zip(*np.nonzero(sk)))
    if not pts:
        return []
    nbr = {p: [q for q in [(p[0] + dy, p[1] + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                           if (dy, dx) != (0, 0)] if q in pts] for p in pts}
    used, polys = set(), []
    starts = [p for p in pts if len(nbr[p]) == 1] or [min(pts)]
    for s in starts + [p for p in pts if p not in used]:
        if s in used:
            continue
        path, cur = [s], s
        used.add(s)
        while True:
            nxt = [q for q in nbr[cur] if q not in used]
            if not nxt:
                break
            cur = nxt[0]
            used.add(cur)
            path.append(cur)
        if len(path) >= 2:
            polys.append(path)
    return polys


def _pattern_polylines(path: Path):
    """Файл эталона -> список нормированных полилиний штрихов + аспект тайла."""
    g = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    dark = g < 210
    h, w = g.shape
    rows = np.flatnonzero(dark.mean(axis=1) > 0.6)
    cols = np.flatnonzero(dark.mean(axis=0) > 0.6)
    t = int(rows[rows < h * 0.3].max()) + 1 if (rows < h * 0.3).any() else 0
    b = int(rows[rows > h * 0.7].min()) if (rows > h * 0.7).any() else h
    l = int(cols[cols < w * 0.3].max()) + 1 if (cols < w * 0.3).any() else 0
    r = int(cols[cols > w * 0.7].min()) if (cols > w * 0.7).any() else w
    if b - t < 8 or r - l < 8:
        return None
    g = g[t:b, l:r]
    H, W = g.shape
    ink = (g < 210).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    polys = []
    for i in range(1, n):
        x, y, w_, h_, area = map(int, stats[i])
        if area < 2:
            continue
        if w_ > 0.6 * W and h_ > 0.4 * H:      # диагональ-разделитель «1/2»
            continue
        comp = (lab[y:y + h_, x:x + w_] == i)
        if area <= 8 and max(w_, h_) <= 4:      # точка -> микро-штрих
            polys.append([((x + w_ / 2) / W, (y + h_ / 2) / H),
                          ((x + w_ / 2 + 1.5) / W, (y + h_ / 2) / H)])
            continue
        try:
            from skimage.morphology import skeletonize
            paths = _walk_skeleton(skeletonize(comp))
        except Exception:
            cnts, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            paths = []
            if cnts:
                ap = cv2.approxPolyDP(max(cnts, key=len), 1.0, True).reshape(-1, 2)
                paths = [[(p[1], p[0]) for p in ap]]
        for path in paths:
            path = path[::2] + [path[-1]]
            polys.append([((px + x) / W, (py + y) / H) for py, px in path])
    if not polys:
        return None
    return dict(polys=polys, aspect=H / W)


def load_patterns(folder):
    out = {}
    d = Path(folder)
    if not d.is_dir():
        return out
    for p in sorted(d.iterdir()):
        if p.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}:
            continue
        pl = _pattern_polylines(p)
        if pl:
            out[p.stem] = pl
    return out


def _find_pattern(desc: str, patterns: dict):
    if not patterns:
        return None
    n = _norm_desc(desc)
    for stem, pat in patterns.items():
        s = _norm_desc(stem)
        if n == s or n.startswith(s + ' с ') or n.startswith(s + ','):
            return pat
    for key, _ in ROCK_KEYWORD_COLORS:
        if key in n:
            cand = [s for s in patterns if key in _norm_desc(s)]
            if cand:
                return patterns[max(cand, key=len)]
    return None


def _texture_coords(pat, xs, zt, zb, tile_w, max_points=9000):
    """Тайлинг штрихов по фронтальной грани слоя (с обрезкой по кровле/подошве)."""
    for scale in (1.0, 1.6):
        tw = tile_w * scale
        th = tw * pat['aspect']
        pad = 0.08 * th
        xmin, xmax = float(xs[0]), float(xs[-1])
        zt_max, zb_min = float(np.max(zt)), float(np.min(zb))
        X, Z = [], []
        ncol = int(np.ceil((xmax - xmin) / tw)) + 1
        nrow = int(np.ceil((zt_max - zb_min) / th)) + 1
        for j in range(nrow):
            zc = zb_min + (j + 0.5) * th
            if zc > zt_max:
                break
            stag = 0.5 if j % 2 else 0.0
            for i in range(ncol + 1):
                xc = xmin + (i + stag) * tw - tw * 0.5
                if xc > xmax + tw * 0.5:
                    continue
                for poly in pat['polys']:
                    cx, cz = [], []
                    for (u, v) in poly:
                        Px = xc + u * tw
                        Pz = zc + th * 0.5 - v * th
                        ok = xmin <= Px <= xmax
                        if ok:
                            zt_i = np.interp(Px, xs, zt)
                            zb_i = np.interp(Px, xs, zb)
                            ok = zb_i + pad < Pz < zt_i - pad
                        if ok:
                            cx.append(Px); cz.append(Pz)
                        elif cx:
                            X += cx + [None]; Z += cz + [None]; cx, cz = [], []
                    if cx:
                        X += cx + [None]; Z += cz + [None]
        if len(X) <= max_points or scale > 1.0:
            return X, Z
    return X, Z


# ---------------------------------------------------------------- чтение таблицы
def read_table(path: Path) -> list[dict]:
    wb = load_workbook(path, data_only=True)
    ws = wb['Sheet1'] if 'Sheet1' in wb.sheetnames else wb.active
    rows = list(ws.iter_rows(values_only=True))
    headers = [str(h).strip() if h is not None else '' for h in rows[0]]

    i_num = headers.index('Номер скважины')
    i_mouth = headers.index('Абсолютная отметка устья')
    i_water = headers.index('Абсолютная отметка уровня подземных вод')

    layer_cols = []
    for j, h in enumerate(headers):
        m = re.fullmatch(r'Абсолютная отметка подошвы слоя (\d+)', h)
        if m:
            d = j + 1 if j + 1 < len(headers) and headers[j + 1].startswith('Описание слоя') else None
            layer_cols.append((int(m.group(1)), j, d))
    layer_cols.sort()

    ore_idx = [j for j, h in enumerate(headers) if h.startswith('Урановые оруднения')]
    ore_groups = []
    k = 0
    while k < len(ore_idx):
        j = ore_idx[k]
        kind = 'low' if 'менее' in headers[j] else 'high'
        j2 = ore_idx[k + 1] if k + 1 < len(ore_idx) and ore_idx[k + 1] == j + 1 else None
        ore_groups.append((kind, j, j2))
        k += 2 if j2 is not None else 1

    wells = []
    for r in rows[1:]:
        if r[i_num] is None:
            continue
        mouth = float(r[i_mouth])
        water = float(r[i_water]) if r[i_water] is not None else None
        layers = []
        for _n, jm, jd in layer_cols:
            if r[jm] is None:
                continue
            layers.append({'bottom_abs': float(r[jm]),
                           'desc': str(r[jd]).strip() if jd is not None and r[jd] else 'Неизвестно'})
        ores = {'low': [], 'high': []}
        for kind, jt, jb in ore_groups:
            if jb is None or r[jt] is None or r[jb] is None:
                continue
            a, b = float(r[jt]), float(r[jb])
            za = a if a > 0.5 * mouth else mouth - a
            zb = b if b > 0.5 * mouth else mouth - b
            ores[kind].append((max(za, zb), min(za, zb)))
        wells.append({'number': str(r[i_num]), 'mouth': mouth, 'water': water,
                      'layers': layers, 'ores': ores})
    return wells


def _well_intervals(w: dict):
    segs, prev = [], w['mouth']
    for L in w['layers']:
        if L['bottom_abs'] < prev - 1e-9:
            segs.append((prev, L['bottom_abs'], L['desc']))
            prev = L['bottom_abs']
    return segs


# ---------------------------------------------------------------- корреляция слоёв
def _sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    ka, kb = _keyword(a), _keyword(b)
    if ka and ka == kb:
        return 0.75
    if ka is None and kb is None and a.split()[:1] == b.split()[:1]:
        return 0.6
    return -1.0


def _keyword(desc: str):
    n = _norm_desc(desc)
    for key, _ in ROCK_KEYWORD_COLORS:
        if key in n:
            return key
    return None


def _needleman_wunsch(c: list[str], w: list[str]):
    n, m = len(c), len(w)
    dp = np.full((n + 1, m + 1), -1e9)
    dp[0, 0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if i:
                dp[i, j] = max(dp[i, j], dp[i - 1, j] + GAP_PENALTY)
            if j:
                dp[i, j] = max(dp[i, j], dp[i, j - 1] + GAP_PENALTY)
            if i and j:
                dp[i, j] = max(dp[i, j], dp[i - 1, j - 1] + _sim(c[i - 1], w[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and dp[i, j] == dp[i - 1, j - 1] + _sim(c[i - 1], w[j - 1]):
            ops.append(('match', i - 1, j - 1)); i -= 1; j -= 1
        elif i and dp[i, j] == dp[i - 1, j] + GAP_PENALTY:
            ops.append(('gap_well', i - 1, None)); i -= 1
        else:
            ops.append(('gap_cons', None, j - 1)); j -= 1
    return ops[::-1]


def correlate_units(well_segs):
    order = sorted(range(len(well_segs)), key=lambda i: -len(well_segs[i]))
    first = order[0]
    consensus = [{'desc': d, 'present': {first: (t, b)}} for (t, b, d) in well_segs[first]]
    for wi in order[1:]:
        segs = well_segs[wi]
        if not segs:
            continue
        ops = _needleman_wunsch([u['desc'] for u in consensus], [s[2] for s in segs])
        new = []
        for op, ci, wj in ops:
            if op == 'match':
                consensus[ci]['present'][wi] = segs[wj][0:2]
                new.append(consensus[ci])
            elif op == 'gap_well':
                new.append(consensus[ci])
            else:
                new.append({'desc': segs[wj][2], 'present': {wi: segs[wj][0:2]}})
        consensus = new
    return consensus


# ---------------------------------------------------------------- горизонты (сплошность)
def build_horizons(units, wells):
    M, W = len(units), len(wells)
    H = np.zeros((M + 1, W))
    H[0] = [w['mouth'] for w in wells]
    for wi in range(W):
        last = 0
        for m, u in enumerate(units, start=1):
            if wi in u['present']:
                top, bot = u['present'][wi]
                for k in range(last + 1, m):
                    H[k][wi] = top
                H[m][wi] = bot
                last = m
        for k in range(last + 1, M + 1):
            H[k][wi] = H[last][wi]
    return H


def _interp_horizon(xs_w, zs_w, xs_dense, smooth):
    if not smooth or len(xs_w) < 3:
        return np.interp(xs_dense, xs_w, zs_w)
    pts = np.column_stack([xs_w, zs_w])
    out = [pts[0]]
    for i in range(len(pts) - 1):
        p0, p1 = pts[max(i - 1, 0)], pts[i]
        p2, p3 = pts[i + 1], pts[min(i + 2, len(pts) - 1)]
        for t in np.linspace(0, 1, 8, endpoint=False):
            t2, t3 = t * t, t ** 3
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t
                              + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(pts[-1])
    arr = np.asarray(out)
    arr = arr[np.argsort(arr[:, 0])]
    return np.interp(xs_dense, arr[:, 0], arr[:, 1])


def _slab_mesh(xs, zt, zb, y0, y1):
    n = len(xs)
    X, Y, Z = [], [], []
    for i in range(n):
        X += [xs[i]] * 4; Y += [y0, y1, y0, y1]; Z += [zt[i], zt[i], zb[i], zb[i]]
    I, J, K = [], [], []

    def quad(a, b, c, d):
        I.extend([a, a]); J.extend([b, c]); K.extend([c, d])

    for s in range(n - 1):
        a, b = 4 * s, 4 * s + 4
        quad(a, a + 1, b + 1, b)
        quad(a + 2, a + 3, b + 3, b + 2)
        quad(a, a + 2, b + 2, b)
        quad(a + 1, a + 3, b + 3, b + 1)
    n4 = 4 * (n - 1)
    quad(0, 1, 3, 2)
    quad(n4, n4 + 1, n4 + 3, n4 + 2)
    return (np.asarray(X), np.asarray(Y), np.asarray(Z),
            np.asarray(I), np.asarray(J), np.asarray(K))


# ---------------------------------------------------------------- линзы
def chain_ores(wells, kind):
    chains = []
    for wi, w in enumerate(wells):
        for (zt, zb) in w['ores'][kind]:
            cen, th = (zt + zb) / 2, (zt - zb)
            best, bd = None, 1e9
            for ch in chains:
                lw = max(ch['present'])
                if lw != wi - 1:
                    continue
                lt, lb = ch['present'][lw]
                tol = max(10.0, 0.7 * max(th, lt - lb))
                d = abs(cen - (lt + lb) / 2)
                if d <= tol and d < bd:
                    best, bd = ch, d
            if best is None:
                best = {'present': {}}
                chains.append(best)
            best['present'][wi] = (zt, zb)
    return [ch for ch in chains if ch['present']]


def _lens_stations(present, xs, spacing):
    pres = sorted(present)
    lo, hi = pres[0], pres[-1]
    st = []
    mid = lambda wi: (present[wi][0] + present[wi][1]) / 2
    if lo > 0:
        st.append(((xs[lo - 1] + xs[lo]) / 2, mid(lo), mid(lo)))
    for wi in range(lo, hi + 1):
        if wi in present:
            zt, zb = present[wi]
        else:
            pl = max(p for p in pres if p < wi)
            pr = min(p for p in pres if p > wi)
            t = (xs[wi] - xs[pl]) / max(1e-9, xs[pr] - xs[pl])
            zt = zb = (1 - t) * mid(pl) + t * mid(pr)
        st.append((xs[wi], zt, zb))
    if hi < len(xs) - 1:
        st.append(((xs[hi] + xs[hi + 1]) / 2, mid(hi), mid(hi)))
    return st


# ---------------------------------------------------------------- подписи с тонкой тенью
def _add_labels(fig, xs, ys, zs, texts, size, color, position, name,
                legendgroup, visible, showlegend_main=True,
                shadow_gap=0.55, shadow_color=None):
    shadow = shadow_color or _shadow_for(color)
    fig.add_trace(go.Scatter3d(
        x=xs, y=[v + shadow_gap for v in ys], z=zs, mode='text', text=texts,
        textposition=position, textfont=dict(size=size, color=shadow),
        showlegend=False, hoverinfo='skip', legendgroup=legendgroup, visible=visible))
    fig.add_trace(go.Scatter3d(
        x=xs, y=ys, z=zs, mode='text', text=texts,
        textposition=position, textfont=dict(size=size, color=color),
        name=name, showlegend=showlegend_main, hoverinfo='skip',
        legendgroup=legendgroup, visible=visible))


# ---------------------------------------------------------------- сборка сцены
def build_figure(wells, spacing=50.0, width=60.0, smooth=False,
                 show_rock_labels=True, show_depth_labels=True,
                 patterns=None, texture_scale=8.0, show_textures=True):
    fig = go.Figure()
    color_cache, seen = {}, set()
    xs_w = [wi * spacing for wi in range(len(wells))]
    y0, y1 = -width / 2, width / 2
    y_rock = y0 - width * 0.10
    y_water = y0 - width * 0.14
    y_depth = y0 - width * 0.20
    y_tex = y0 - 0.6                      # текстура чуть перед фронтальной гранью
    well_segs = [_well_intervals(w) for w in wells]
    units = correlate_units(well_segs)
    H = build_horizons(units, wells)
    M = len(units)

    dense = np.linspace(xs_w[0], xs_w[-1], max(40, 25 * len(wells)))
    xs = np.concatenate([[xs_w[0] - spacing / 2], dense, [xs_w[-1] + spacing / 2]])
    Z = np.zeros((M + 1, len(xs)))
    for m in range(M + 1):
        zi = _interp_horizon(xs_w, H[m], dense, smooth)
        Z[m] = np.concatenate([[zi[0]], zi, [zi[-1]]])

    rock_lbl = {'x': [], 'z': [], 'text': []}
    depth_lbl = {'x': [], 'z': [], 'text': []}

    # --- сплошной стек слоёв: бледный цвет + текстура породы
    for m, u in enumerate(units, start=1):
        zt, zb = Z[m - 1], Z[m]
        if float(np.max(zt - zb)) < 0.05:
            continue
        name = u['desc']
        X, Y, ZZ, I, J, K = _slab_mesh(xs, zt, zb, y0, y1)
        first = name not in seen
        seen.add(name)
        th = H[m - 1] - H[m]
        fig.add_trace(go.Mesh3d(
            x=X, y=Y, z=ZZ, i=I, j=J, k=K, color=_pale(rock_color(name, color_cache)),
            opacity=1.0, flatshading=True, lighting=dict(ambient=0.85, diffuse=0.45),
            name=name, legendgroup=name, showlegend=first,
            hovertemplate=(f"<b>{name}</b><br>Слой {m}"
                           f"<br>Мощность по скважинам: "
                           f"{th[th > 0].min() if (th > 0).any() else 0:.2f} … "
                           f"{th.max():.2f} м<extra></extra>")))
        if show_textures and patterns:
            pat = _find_pattern(name, patterns)
            if pat:
                TX, TZ = _texture_coords(pat, xs, zt, zb, texture_scale)
                if len(TX) > 2:
                    fig.add_trace(go.Scatter3d(
                        x=TX,
                        y=[y_tex if v is not None else None for v in TX],
                        z=TZ, mode='lines',
                        line=dict(color=TEXTURE_INK_COLOR, width=1.6),
                        opacity=0.85, showlegend=False, hoverinfo='skip'))
        for wi in range(len(wells)):
            if th[wi] > 0.5:
                rock_lbl['x'].append(xs_w[wi] - 10)
                rock_lbl['z'].append((H[m - 1][wi] + H[m][wi]) / 2)
                rock_lbl['text'].append(name)
                break

    for wi, w in enumerate(wells):
        for m in range(1, M + 1):
            if H[m][wi] < H[m - 1][wi] - 1e-6:
                depth_lbl['x'].append(xs_w[wi] + 10)
                depth_lbl['z'].append(H[m][wi])
                depth_lbl['text'].append(f"{w['mouth'] - H[m][wi]:.1f} м")

    # --- урановые линзы (неоновые плиты перед срезом)
    for kind, col, title in (('high', ORE_HIGH_COLOR, 'Оруднение ≥0.01%'),
                             ('low', ORE_LOW_COLOR, 'Оруднение <0.01%')):
        for ch in chain_ores(wells, kind):
            st = _lens_stations(ch['present'], xs_w, spacing)
            if len(st) < 2:
                continue
            lx = np.array([p[0] for p in st])
            lzt = np.array([p[1] for p in st])
            lzb = np.array([p[2] for p in st])
            X, Y, ZZ, I, J, K = _slab_mesh(lx, lzt, lzb, y0 - width * 0.06, y0 - width * 0.02)
            first = title not in seen
            seen.add(title)
            fig.add_trace(go.Mesh3d(
                x=X, y=Y, z=ZZ, i=I, j=J, k=K, color=col, opacity=1.0, flatshading=True,
                lighting=dict(ambient=1.0, diffuse=0.25, specular=0.0, roughness=1.0),
                name=title, legendgroup=title, showlegend=first,
                hovertemplate=(f"<b>{title}</b><br>Скважин: {len(ch['present'])}"
                               f"<extra></extra>")))

    # --- УГВ: только между скважинами, где он задан; мягкая отрисовка
    w_present = [(i, w['water']) for i, w in enumerate(wells) if w['water'] is not None]
    if w_present:
        runs, cur = [], [w_present[0]]
        for idx, val in w_present[1:]:
            if idx == cur[-1][0] + 1:
                cur.append((idx, val))
            else:
                runs.append(cur); cur = [(idx, val)]
        runs.append(cur)
        first_legend = 'УГВ' not in seen
        for ri, run in enumerate(runs):
            rx = np.array([xs_w[i] for i, _ in run], float)
            rz = np.array([v for _, v in run], float)
            if len(run) >= 2:
                gx = np.linspace(rx[0], rx[-1], max(2, 8 * (len(run) - 1)))
                gz = np.interp(gx, rx, rz)
                X = np.concatenate([gx, gx])
                Y = np.concatenate([np.full_like(gx, y0), np.full_like(gx, y1)])
                ZZ = np.concatenate([gz, gz])
                I, J, K = [], [], []
                n = len(gx)
                for s in range(n - 1):
                    I += [s, s]; J += [s + 1, n + s + 1]; K += [n + s + 1, n + s]
                    I += [s, s + 1]; J += [n + s + 1, n + s]; K += [n + s, s]
                fig.add_trace(go.Mesh3d(x=X, y=Y, z=ZZ, i=I, j=J, k=K, color=WATER_COLOR,
                                        opacity=0.25, showlegend=False, hoverinfo='skip'))
                fig.add_trace(go.Scatter3d(
                    x=gx, y=np.full_like(gx, y_water), z=gz, mode='lines',
                    line=dict(color=WATER_COLOR, width=4),
                    name='УГВ', legendgroup='water', showlegend=(ri == 0 and first_legend),
                    hovertemplate='УГВ: %{z:.2f} м<extra></extra>'))
                fig.add_trace(go.Scatter3d(
                    x=gx, y=np.full_like(gx, y0 - 0.6), z=gz, mode='lines',
                    line=dict(color=WATER_COLOR, width=2),
                    showlegend=False, hoverinfo='skip'))
        wx = np.array([xs_w[i] for i, _ in w_present], float)
        wz = np.array([v for _, v in w_present], float)
        fig.add_trace(go.Scatter3d(
            x=wx, y=np.full_like(wx, y_water), z=wz, mode='markers',
            marker=dict(size=5, color=WATER_COLOR, symbol='diamond',
                        line=dict(color='#ffffff', width=1)),
            legendgroup='water', showlegend=False,
            hovertemplate='УГВ %{z:.2f} м<extra></extra>'))
        _add_labels(fig, [v - 2 for v in wx], [y_water] * len(wx), list(wz),
                    [f'УГВ {v:.1f} м' for v in wz], 9, WATER_LABEL_COLOR, 'top left',
                    'УГВ (отметки)', 'water', True, showlegend_main=False, shadow_gap=0.5)

    # --- оси скважин и шапки
    for wi, w in enumerate(wells):
        fig.add_trace(go.Scatter3d(
            x=[xs_w[wi], xs_w[wi]], y=[y0 - 1, y0 - 1], z=[w['mouth'], H[M][wi]],
            mode='lines', line=dict(color='#333', width=3),
            name='Скважины', legendgroup='wells', showlegend=('wells' not in seen),
            hovertemplate=f"Скв. {w['number']}<extra></extra>"))
        seen.add('wells')
        fig.add_trace(go.Scatter3d(
            x=[xs_w[wi]], y=[y_rock], z=[w['mouth'] + 4], mode='text',
            text=[f"№{w['number']}<br>устье {w['mouth']:.1f} м"],
            textfont=dict(size=11, color='#2b2f36'), showlegend=False, hoverinfo='skip'))

    # --- подписи пород и глубин
    _add_labels(fig, rock_lbl['x'], [y_rock] * len(rock_lbl['x']), rock_lbl['z'],
                rock_lbl['text'], 9, '#262a2f', 'middle right',
                'Подписи пород', 'rock',
                True if show_rock_labels else 'legendonly', shadow_gap=0.5)
    _add_labels(fig, depth_lbl['x'], [y_depth] * len(depth_lbl['x']), depth_lbl['z'],
                depth_lbl['text'], 10, '#f2f4f7', 'middle left',
                'Подписи глубин (м)', 'depth',
                True if show_depth_labels else 'legendonly',
                shadow_gap=0.5, shadow_color='#3a3f45')

    fig.update_layout(
        title='3D-блоковая модель: сплошной срез слоёв, линзы, УГВ',
        scene=dict(aspectmode='data',
                   xaxis_title='X, м (вдоль профиля)', yaxis_title='Y, м',
                   zaxis_title='Абсолютная отметка, м',
                   camera=dict(eye=dict(x=1.5, y=-1.8, z=0.5))),
        legend=dict(itemsizing='constant'),
        margin=dict(l=0, r=0, t=40, b=0))
    return fig


def main():
    ap = argparse.ArgumentParser(description='Таблица скважин -> сплошная 3D-блоковая модель с текстурами')
    ap.add_argument('table', help='result.xlsx / Разрез_1.xlsx')
    ap.add_argument('--out', default='model_3d.html')
    ap.add_argument('--spacing', type=float, default=50.0, help='шаг скважин по X, м')
    ap.add_argument('--width', type=float, default=60.0, help='ширина блока по Y, м')
    ap.add_argument('--smooth', action='store_true', help='Catmull-Rom сглаживание горизонтов')
    ap.add_argument('--patterns', type=Path, default=Path(__file__).resolve().parent / 'patterns',
                    help='папка с текстурами пород (имя файла = название породы)')
    ap.add_argument('--texture-scale', type=float, default=8.0, help='ширина тайла текстуры, м')
    ap.add_argument('--no-textures', action='store_true', help='отключить текстуры')
    ap.add_argument('--hide-rock-labels', action='store_true')
    ap.add_argument('--hide-depth-labels', action='store_true')
    args = ap.parse_args()

    wells = read_table(Path(args.table))
    patterns = None if args.no_textures else load_patterns(args.patterns)
    fig = build_figure(wells, spacing=args.spacing, width=args.width, smooth=args.smooth,
                       show_rock_labels=not args.hide_rock_labels,
                       show_depth_labels=not args.hide_depth_labels,
                       patterns=patterns, texture_scale=args.texture_scale,
                       show_textures=not args.no_textures)
    fig.write_html(args.out, include_plotlyjs='inline')
    print(f'Скважин: {len(wells)}; текстур загружено: {len(patterns or {})} -> {args.out}')


if __name__ == '__main__':
    main()
