# The adapter returns plain JSON-compatible objects. Validate the integration boundary.
import math

def validate_result(result):
    if not isinstance(result, dict) or not isinstance(result.get('profiles'), list):
        raise ValueError('Ожидается объект с массивом profiles')
    def number(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('Ожидается конечное число')
    ids = set()
    for profile in result['profiles']:
        if not profile.get('id') or profile['id'] in ids:
            raise ValueError('Идентификаторы профилей должны быть уникальными')
        ids.add(profile['id'])
        wells = set()
        for well in profile['boreholes']:
            if not well.get('id') or well['id'] in wells:
                raise ValueError('Повторяющийся идентификатор скважины')
            wells.add(well['id'])
            number(well['mouth']); previous = well['mouth']
            if well.get('water') is not None: number(well['water'])
            if well.get('x') is not None: number(well['x'])
            if well.get('y') is not None: number(well['y'])
            for index, layer in enumerate(well['layers']):
                number(layer['bottom'])
                if layer['bottom'] > previous and index > 0: raise ValueError('Нарушен порядок подошв')
                if not isinstance(layer.get('lithology'), str): raise ValueError('Нет описания слоя')
                previous = layer['bottom']
    return result
