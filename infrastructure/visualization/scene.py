import json
import math
import re
from .build_3d_model import build_figure


def _number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _description(value):
    text = str(value or '').strip()
    text = re.sub(r'^(?:Требует проверки|Требуется проверка)\s*:\s*', '', text, flags=re.I)
    return text or 'Не определено'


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
        for l in w.get('layers') or []:
            bottom = _number(l.get('bottom'))
            if bottom is None or bottom >= top:
                continue
            layers.append(dict(id=l.get('id'), bottom_abs=bottom,
                               desc=_description(l.get('lithology'))))
            top = bottom
        if not layers:
            skipped += 1
            continue
        ores = {}
        for key in ('high', 'low'):
            ores[key] = []
            for pair in w.get('ore_' + key) or []:
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    continue
                a, b = map(_number, pair)
                if a is None or b is None or a == b:
                    continue
                ores[key].append((max(mouth-a, mouth-b), min(mouth-a, mouth-b)))
        wells.append(dict(id=w.get('id'), number=w.get('number', '—'),
                          mouth=mouth, water=_number(w.get('water')),
                          layers=layers, ores=ores))
    if not wells:
        return dict(data=[], layout={}, note='Нет интервалов для построения модели. ' +
                    f'Пропущено скважин: {skipped}.')
    fig = build_figure(wells)
    fig.update_layout(template='plotly_dark', paper_bgcolor='#191e26',
                      plot_bgcolor='#191e26', font=dict(color='#e0e5eb'),
                      title=None, margin=dict(l=0, r=0, t=8, b=0))
    for tr in fig.data:
        if getattr(tr, 'mode', None) == 'text':
            tr.textfont.color = '#dce7ed'
    obj = json.loads(fig.to_json())
    return dict(data=obj['data'], layout=obj['layout'],
                note='Шаг скважин условный: 50 м, радиус условный: 6 м. '
                     f'Пропущено без пригодных слоёв: {skipped}.')
