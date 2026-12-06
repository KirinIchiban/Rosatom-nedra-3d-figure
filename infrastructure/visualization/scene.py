"""Connect stored GeoSection data to the continuous geological block model."""
import json
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from plotly.utils import PlotlyJSONEncoder
from .build_3d_model import build_figure, load_patterns, LEGEND_WIDTH, AXIS_TICK_COLOR


def _number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _description(value):
    text = str(value or '').strip()
    text = re.sub(r'^(?:(?:Требует проверки|Требуется проверка)\s*:\s*)+', '', text, flags=re.I)
    text = re.sub(r'\s*\(вариант\s+[^)]*\)', '', text, flags=re.I)
    return text.strip() or 'Не определено'


@lru_cache(maxsize=4)
def _patterns(folder):
    patterns = load_patterns(folder)
    # Same aliases as in the known recognition pipeline. Keep Russian filenames too.
    aliases = {
        'aleurite': 'Алевриты', 'sand_mixed': 'Пески разнозернистые слабосвязанные',
        'sand_aleuritic': 'Пески разнозернистые, с прослоями алевритистых',
        'basalt_porous': 'Базальты крупнопористые, пузыристые, шлаковидные',
        'granite_leuco': 'Граниты',
        'granite_hb': 'Граниты средне-, реже мелкозернистые роговообманково-биотитовые и биотитовые',
        'weathering': 'Кора выветривания гранитов', 'clay': 'Глины',
        'gneiss': 'Гнейсы', 'diorite': 'Диориты', 'syenite': 'Сиениты',
    }
    for stem, pattern in list(patterns.items()):
        base = stem.split('#', 1)[0]
        patterns.setdefault(aliases.get(base, base), pattern)
    return patterns


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        # Plotly 6 may already have encoded an ndarray as a typed array.
        if 'bdata' in value and 'dtype' in value:
            import base64
            data = np.frombuffer(base64.b64decode(value['bdata']), dtype=np.dtype(value['dtype']))
            shape = value.get('shape')
            if shape:
                dims = tuple(int(x) for x in str(shape).split(',')) if isinstance(shape, str) else tuple(shape)
                data = data.reshape(dims)
            return data.tolist()
        return {k: _json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    return value


def build_scene(profile):
    wells = []
    skipped = 0
    for w in profile.get('boreholes', []):
        mouth = _number(w.get('mouth'))
        if mouth is None:
            skipped += 1
            continue
        layers = []
        top = mouth
        for layer in w.get('layers') or []:
            bottom = _number(layer.get('bottom'))
            if bottom is None or bottom >= top:
                continue
            layers.append(dict(id=layer.get('id'), bottom_abs=bottom,
                               desc=_description(layer.get('lithology'))))
            top = bottom
        if not layers:
            skipped += 1
            continue
        ores = {'high': [], 'low': []}
        for key in ores:
            for pair in w.get('ore_' + key) or []:
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    continue
                a, b = map(_number, pair)
                if a is None or b is None or min(a, b) < 0 or a == b:
                    continue
                zt, zb = min(mouth, mouth - min(a, b)), max(top, mouth - max(a, b))
                if zt > zb:
                    ores[key].append((zt, zb))
        wells.append(dict(id=w.get('id'), number=w.get('number', '—'),
                          mouth=mouth, water=_number(w.get('water')),
                          layers=layers, ores=ores))
    if not wells:
        return dict(data=[], layout={}, note=f'Нет пригодных слоёв. Пропущено скважин: {skipped}.')

    folder = Path(__file__).resolve().parents[2] / 'recognition' / 'patterns'
    patterns = _patterns(str(folder))
    fig = build_figure(wells, spacing=50.0, width=60.0, smooth=False,
                       patterns=patterns, show_textures=bool(patterns))
    axis = dict(backgroundcolor='#202935', gridcolor='#48586a',
                zerolinecolor='#48586a', color='#dce7ed', showbackground=True,
                tickfont=dict(size=11, color=AXIS_TICK_COLOR),
                tickcolor=AXIS_TICK_COLOR, ticks='outside')
    fig.update_layout(template='plotly_dark', paper_bgcolor='#191e26',
                      plot_bgcolor='#191e26', font=dict(color='#e0e5eb'),
                      title=None, margin=dict(l=8, r=LEGEND_WIDTH, t=8, b=8, autoexpand=False),
                      scene=dict(xaxis=axis, yaxis=axis, zaxis=axis))
    obj = json.loads(json.dumps(_json_value(fig.to_plotly_json()), cls=PlotlyJSONEncoder))
    note = ('Блоковая модель · интерполяция между скважинами. '
            'Шаг 50 м и ширина 60 м условные. '
            f'Пропущено скважин: {skipped}.')
    if not patterns:
        note += ' Эталоны текстур не найдены — показаны цвета пород.'
    return dict(data=obj['data'], layout=obj['layout'], note=note)
