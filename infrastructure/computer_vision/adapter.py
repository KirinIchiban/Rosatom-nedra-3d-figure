from pathlib import Path
from tempfile import TemporaryDirectory
from recognition.pipeline import PipelineConfig, process_sheet, load_material_library


class PipelineRecognizer:
    def __init__(self):
        self.cfg = PipelineConfig()
        self.ocr = None
        self.library = None

    def process(self, path, metadata, progress):
        progress(0)
        for folder in (self.cfg.patterns_dir, self.cfg.impurities_dir):
            if not Path(folder).is_dir():
                raise FileNotFoundError(f'Не найдена папка эталонов: {folder}')
        if self.library is None:
            self.library = load_material_library(self.cfg)
        if self.ocr is None:
            try:
                from glypho import Glypho
            except ImportError as exc:
                raise RuntimeError("Не установлен или не упакован Glypho OCR: " + str(exc)) from exc
            self.ocr = Glypho(quality='balanced')
        with TemporaryDirectory(prefix='geosection-') as tmp:
            details = process_sheet(str(path), str(Path(tmp) / 'result.xlsx'),
                                    cfg=self.cfg, ocr=self.ocr, library=self.library,
                                    return_details=True, verbose=False)
        result = adapt_result(details)
        progress(100)
        return result


def adapt_result(details):
    profiles = {p['id']: dict(id=p['id'], name='Разрез ' + p['id'],
                              bbox=p['bbox'], boreholes=[]) for p in details['profiles']}
    for r in details['records']:
        p = profiles[r['profile_id']]
        layers = [dict(id=str(i+1), bottom=float(l['bottom_elev']),
                       lithology=l['description'], confident=l['confident'],
                       source=dict(point=l['source_point'], kind='measured',
                                   note='Подошва рассчитана пайплайном по вертикальной шкале; точка в координатах исходного листа.'))
                  for i,l in enumerate(r['layers'])]
        p['boreholes'].append(dict(id=str(r['well_index']), number=str(r['number']),
            mouth=r['mouth'], water=r['water'], depth=r['depth'], x=None, y=None,
            layers=layers, ore_high=r['ore_high'], ore_low=r['ore_low']))
    return dict(schema_version=1, demo=False, pipeline_format=True, profiles=list(profiles.values()),
                pending=details['pending'], bottom_diagnostics=details['bottoms'],
                material_diagnostics=details['materials'],
                coordinate_note='Расстояния между скважинами условные: 50 м; географические координаты не определены.')
