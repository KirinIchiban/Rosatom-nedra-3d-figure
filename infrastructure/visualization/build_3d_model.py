# -*- coding: utf-8 -*-
"""3D-модель скважин по таблице result.xlsx (формат примера «Разрез_1.xlsx»).

Модель: ряд цилиндров-скважин; сегменты цилиндров = слои (цвет = порода),
накладные неоновые полосы = урановые линзы (<0.01% и >=0.01%),
синее кольцо = УГВ. Вертикаль = абсолютные отметки, м (масштаб 1:1:1).
Подписи пород и глубин включаются/выключаются кликом по легенде.

pip install plotly openpyxl numpy
python build_3d_model.py result.xlsx --out model_3d.html
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from openpyxl import load_workbook

# ---------------------------------------------------------------- палитра
ROCK_KEYWORD_COLORS = [
    ('кора выветривания', '#8c6d46'),
    ('базальт',           '#4d4d4d'),
    ('гранодиорит',       '#c49a6c'),
    ('гранит',            '#e8a3a3'),
    ('алеврит',           '#9fb8a0'),
    ('песк',              '#f2d16b'),
    ('глин',              '#7f9fc4'),
    ('супес',             '#d9c27f'),
    ('угл',               '#2b2b2b'),
]
FALLBACK = ['#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#8c564b',
            '#7f7f7f', '#bcbd22', '#17becf', '#aec7e8', '#ffbb78',
            '#c5b0d5', '#c49c94']
ORE_HIGH_COLOR = '#ff00ff'   # >= 0.01% — неоновый маджента
ORE_LOW_COLOR = '#00ff66'    # <  0.01% — неоновый зелёный
WATER_COLOR = '#1f77b4'


def rock_color(desc: str, cache: dict) -> str:
    low = desc.lower()
    for key, col in ROCK_KEYWORD_COLORS:
        if key in low:
            return col
    if desc not in cache:
        cache[desc] = FALLBACK[len(cache) % len(FALLBACK)]
    return cache[desc]


# ---------------------------------------------------------------- чтение таблицы
def read_table(path: Path) -> list[dict]:
    wb = load_workbook(path, data_only=True)
    ws = wb['Sheet1'] if 'Sheet1' in wb.sheetnames else wb.active
    rows = list(ws.iter_rows(values_only=True))
    headers = [str(h).strip() if h is not None else '' for h in rows[0]]

    i_num = headers.index('Номер скважины')
    i_mouth = headers.index('Абсолютная отметка устья')
    i_water = headers.index('Абсолютная отметка уровня подземных вод')

    layer_cols = []                      # (n, idx_mark, idx_desc)
    for j, h in enumerate(headers):
        m = re.fullmatch(r'Абсолютная отметка подошвы слоя (\d+)', h)
        if m:
            d = j + 1 if j + 1 < len(headers) and headers[j + 1].startswith('Описание слоя') else None
            layer_cols.append((int(m.group(1)), j, d))
    layer_cols.sort()

    ore_idx = [j for j, h in enumerate(headers) if h.startswith('Урановые оруднения')]
    ore_groups = []                      # (kind, j_top, j_bottom)
    k = 0
    while k < len(ore_idx):
        j = ore_idx[k]
        kind = 'low' if 'менее' in headers[j] else 'high'
        j2 = next((m.max_col - 1 for m in ws.merged_cells.ranges if m.min_row == 1 and m.max_row == 1 and m.min_col == j + 1 and m.max_col == j + 2), None)
        if j2 is None and k + 1 < len(ore_idx) and ore_idx[k + 1] == j + 1 and headers[j + 1] == headers[j]:
            j2 = j + 1
        ore_groups.append((kind, j, j2))
        k += 2 if j2 is not None and k + 1 < len(ore_idx) and ore_idx[k + 1] == j2 else 1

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
            # в примере границы оруднения — глубины (м); если абсолютные — берём как есть
            za = a if a > 0.5 * mouth else mouth - a
            zb = b if b > 0.5 * mouth else mouth - b
            ores[kind].append((max(za, zb), min(za, zb)))   # (top_abs, bottom_abs)
        wells.append({'number': str(r[i_num]), 'mouth': mouth, 'water': water,
                      'layers': layers, 'ores': ores})
    wb.close()
    return wells


# ---------------------------------------------------------------- геометрия
def cylinder_mesh(x: float, z0: float, z1: float, r: float, n: int = 28, y: float = 0.0):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xs, ys = x + r * np.cos(t), y + r * np.sin(t)
    X = np.concatenate([xs, xs, [x], [x]])
    Y = np.concatenate([ys, ys, [y], [y]])
    Z = np.concatenate([np.full(n, z0), np.full(n, z1), [z0], [z1]])
    i, j, k = [], [], []
    for a in range(n):
        b = (a + 1) % n
        i += [a, a]; j += [b, n + b]; k += [n + b, n + a]          # бок
        i += [2 * n]; j += [b]; k += [a]                          # днище
        i += [2 * n + 1]; j += [n + a]; k += [n + b]              # крышка
    return X, Y, Z, i, j, k


def circle(x: float, z: float, r: float, n: int = 48, y: float = 0.0):
    t = np.linspace(0, 2 * np.pi, n)
    return x + r * np.cos(t), y + r * np.sin(t), np.full(n, z)


# ---------------------------------------------------------------- сборка сцены
def build_figure(wells: list[dict], spacing: float = 50.0, radius: float = 6.0,
                 show_rock_labels: bool = True, show_depth_labels: bool = True) -> go.Figure:
    fig = go.Figure()
    color_cache: dict = {}
    seen_legend: set = set()
    rock_lbl = {'x': [], 'y': [], 'z': [], 'text': []}
    depth_lbl = {'x': [], 'y': [], 'z': [], 'text': []}

    for wi, w in enumerate(wells):
        x = wi * spacing
        mouth = w['mouth']
        # кровля первого слоя в таблице не хранится — начинаем цилиндр от устья
        segs = []
        prev = mouth
        for L in w['layers']:
            if L['bottom_abs'] < prev - 1e-9:
                segs.append((prev, L['bottom_abs'], L['desc'], L.get('id')))
                prev = L['bottom_abs']
        if not segs:
            continue

        # --- сегменты пород
        for (z0, z1, desc, layer_id) in segs:
            col = rock_color(desc, color_cache)
            X, Y, Z, i, j, k = cylinder_mesh(x, z1, z0, radius)
            first = desc not in seen_legend
            seen_legend.add(desc)
            d0, d1 = mouth - z0, mouth - z1
            fig.add_trace(go.Mesh3d(
                x=X, y=Y, z=Z, i=i, j=j, k=k, color=col, opacity=1.0, flatshading=True,
                lighting=dict(ambient=0.8, diffuse=0.5),
                name=desc, legendgroup=desc, showlegend=first,
                customdata=[[w.get('id'), layer_id] for _ in X],
                hovertemplate=(f"<b>Скв. {w['number']}</b><br>{desc}"
                               f"<br>Отметки: {z0:.2f} … {z1:.2f} м"
                               f"<br>Глубины: {d0:.2f} … {d1:.2f} м"
                               f"<br>Мощность: {d1 - d0:.2f} м<extra></extra>")))
            # чёрное кольцо-граница подошвы
            cx, cy, cz = circle(x, z1, radius * 1.02)
            fig.add_trace(go.Scatter3d(
                x=cx, y=cy, z=cz, mode='lines', line=dict(color='#222', width=2),
                showlegend=False,
                hovertemplate=f"Подошва: {z1:.2f} м (гл. {mouth - z1:.2f} м)<extra></extra>"))
            # подписи
            rock_lbl['x'].append(x - radius * 1.6); rock_lbl['y'].append(0)
            rock_lbl['z'].append((z0 + z1) / 2); rock_lbl['text'].append(desc)
            depth_lbl['x'].append(x + radius * 1.6); depth_lbl['y'].append(0)
            depth_lbl['z'].append(z1); depth_lbl['text'].append(f"{mouth - z1:.1f} м")

        # --- урановые линзы: яркая непрозрачная накладная полоса + кольца-кромки
        for kind, col, title in (('high', ORE_HIGH_COLOR, 'Оруднение ≥0.01%'),
                                 ('low', ORE_LOW_COLOR, 'Оруднение <0.01%')):
            for (zt, zb) in w['ores'][kind]:
                X, Y, Z, i, j, k = cylinder_mesh(x, zb, zt, radius * 1.35)
                first = title not in seen_legend
                seen_legend.add(title)
                fig.add_trace(go.Mesh3d(
                    x=X, y=Y, z=Z, i=i, j=j, k=k, color=col, opacity=1.0, flatshading=True,
                    # ambient=1 убирает затенение — цвет остаётся чисто неоновым
                    lighting=dict(ambient=1.0, diffuse=0.25, specular=0.0, roughness=1.0),
                    name=title, legendgroup=title, showlegend=first,
                    hovertemplate=(f"<b>Скв. {w['number']}</b><br>{title}"
                                   f"<br>Глубины: {mouth - zt:.2f} … {mouth - zb:.2f} м"
                                   f"<br>Отметки: {zt:.2f} … {zb:.2f} м<extra></extra>")))
                for zz in (zt, zb):
                    cx, cy, cz = circle(x, zz, radius * 1.42)
                    fig.add_trace(go.Scatter3d(
                        x=cx, y=cy, z=cz, mode='lines', line=dict(color=col, width=8),
                        showlegend=False,
                        hovertemplate=f"{title}: гл. {mouth - zz:.2f} м<extra></extra>"))

        # --- уровень подземных вод (кольцо снаружи линз)
        if w['water'] is not None:
            cx, cy, cz = circle(x, w['water'], radius * 1.6)
            first = 'УГВ' not in seen_legend
            seen_legend.add('УГВ')
            fig.add_trace(go.Scatter3d(
                x=cx, y=cy, z=cz, mode='lines', line=dict(color=WATER_COLOR, width=6),
                name='УГВ', legendgroup='УГВ', showlegend=first,
                hovertemplate=f"УГВ: {w['water']:.2f} м<extra></extra>"))

        # --- шапка скважины
        fig.add_trace(go.Scatter3d(
            x=[x], y=[0], z=[mouth + 4], mode='text',
            text=[f"№{w['number']}<br>устье {mouth:.1f} м"],
            textfont=dict(size=12, color='#000'), showlegend=False, hoverinfo='skip'))

    # --- переключаемые подписи
    fig.add_trace(go.Scatter3d(
        x=rock_lbl['x'], y=rock_lbl['y'], z=rock_lbl['z'], mode='text',
        text=rock_lbl['text'], textposition='middle left',
        textfont=dict(size=9, color='#333'), name='Подписи пород',
        visible=True if show_rock_labels else 'legendonly', hoverinfo='skip'))
    fig.add_trace(go.Scatter3d(
        x=depth_lbl['x'], y=depth_lbl['y'], z=depth_lbl['z'], mode='text',
        text=depth_lbl['text'], textposition='middle right',
        textfont=dict(size=9, color='#0055aa'), name='Подписи глубин (м)',
        visible=True if show_depth_labels else 'legendonly', hoverinfo='skip'))

    fig.update_layout(
        title='3D-модель скважин: слои, урановые линзы, УГВ',
        scene=dict(
            aspectmode='data',                      # честный масштаб 1:1:1
            xaxis_title='X, м (положение вдоль профиля, схематично)',
            yaxis_title='', zaxis_title='Абсолютная отметка, м',
            yaxis=dict(showticklabels=False),
            camera=dict(eye=dict(x=1.7, y=-1.7, z=0.55))),
        legend=dict(itemsizing='constant'),
        margin=dict(l=0, r=0, t=40, b=0))
    return fig


def main():
    ap = argparse.ArgumentParser(description='Таблица скважин -> интерактивная 3D-модель')
    ap.add_argument('table', help='result.xlsx / Разрез_1.xlsx')
    ap.add_argument('--out', default='model_3d.html')
    ap.add_argument('--spacing', type=float, default=50.0, help='шаг между скважинами по X, м')
    ap.add_argument('--radius', type=float, default=6.0, help='радиус цилиндра, м')
    ap.add_argument('--hide-rock-labels', action='store_true')
    ap.add_argument('--hide-depth-labels', action='store_true')
    args = ap.parse_args()

    wells = read_table(Path(args.table))
    fig = build_figure(wells, spacing=args.spacing, radius=args.radius,
                       show_rock_labels=not args.hide_rock_labels,
                       show_depth_labels=not args.hide_depth_labels)
    fig.write_html(args.out, include_plotlyjs='inline')   # автономный офлайн-файл
    print(f'Скважин: {len(wells)} -> {args.out}')


if __name__ == '__main__':
    main()