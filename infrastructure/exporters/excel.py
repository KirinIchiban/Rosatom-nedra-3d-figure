from openpyxl import load_workbook


def _export_legacy(result, template, target):
    """One worksheet for all boreholes of the source image, in profile order."""
    profiles = result['profiles']
    rows = [(profile, well) for profile in profiles for well in profile['boreholes']]
    if any(len(well['layers']) > 18 for _, well in rows):
        raise ValueError('Шаблон поддерживает не более 18 слоёв на скважину; требуется согласование формата.')
    wb = load_workbook(template)
    try:
        ws = wb.active
        if ws.max_row > 1:
            ws.delete_rows(2, ws.max_row - 1)
        # Keep original template headers and worksheet name (Sheet1).
        numbers = {}
        for r, (profile, well) in enumerate(rows, 2):
            number = str(well['number'])
            numbers[number] = numbers.get(number, 0) + 1
            values = [well['number'], well['mouth'], well.get('water')] + [None] * 38
            for k, layer in enumerate(well['layers']):
                values[3+2*k:5+2*k] = [layer['bottom'], layer['lithology']]
            ore = well.get('ore_template') or [None, None]
            values[39:41] = ore[:2] if len(ore) == 2 else [None, None]
            for col, value in enumerate(values, 1):
                cell = ws.cell(r, col, value)
                if isinstance(value, str):
                    cell.data_type = 's'
                if isinstance(value, (int, float)):
                    cell.number_format = '0.00' if col != 1 else '0'
        info = wb.create_sheet('Сведения')
        info.append(['Режим', 'ДЕМОНСТРАЦИЯ — не результат OCR' if result.get('demo') else 'Результат обработки'])
        info.append(['Формат', 'Все профили исходного листа объединены; AN–AO сохранены без интерпретации.'])
        info.append(['Разрезов', len(profiles)])
        info.append(['Записей скважин', len(rows)])
        duplicates = [number for number, count in numbers.items() if count > 1]
        if duplicates:
            info.append(['Повторяющиеся номера (требуют проверки)', ', '.join(duplicates)])
        info.append(['Строка Sheet1', 'Профиль', 'Номер скважины'])
        for r, (profile, well) in enumerate(rows, 2):
            info.append([r, str(profile.get('name') or profile['id']), str(well['number'])])
            for cell in info[info.max_row][1:]:
                cell.data_type = 's'
        info.column_dimensions['A'].width = 44
        info.column_dimensions['B'].width = 65
        info.column_dimensions['C'].width = 24
        wb.save(target)
    finally:
        wb.close()


def export_excel(result, template, target):
    if result.get('demo') or not result.get('pipeline_format'):
        return _export_legacy(result, template, target)
    from recognition.pipeline import write_result_xlsx
    rows = []
    for p in result['profiles']:
        for w in p['boreholes']:
            rows.append(dict(number=int(w['number']), mouth=w['mouth'], water=w.get('water'),
                layers=[dict(bottom_elev=l['bottom'], description=l['lithology']) for l in w['layers']],
                ore_high=w.get('ore_high', []), ore_low=w.get('ore_low', [])))
    write_result_xlsx(rows, target)
