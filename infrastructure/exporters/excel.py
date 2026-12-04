from openpyxl import load_workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

def export_excel(result, template, target):
    for profile in result['profiles']:
        for well in profile['boreholes']:
            if len(well['layers'])>18: raise ValueError('Шаблон поддерживает не более 18 слоёв на скважину; требуется согласование формата.')
    wb=load_workbook(template); base=wb.active
    base.delete_rows(2,base.max_row)
    for index,profile in enumerate(result['profiles'],1):
        ws=base if index==1 else wb.copy_worksheet(base)
        if index>1: ws.delete_rows(2,ws.max_row)
        ws.title=f'Профиль {index}'
        for r,well in enumerate(profile['boreholes'],2):
            values=[well['number'],well['mouth'],well.get('water')]+[None]*38
            for k,layer in enumerate(well['layers']): values[3+2*k:5+2*k]=[layer['bottom'],layer['lithology']]
            ore=well.get('ore_template') or [None,None]; values[39:41]=ore[:2] if len(ore)==2 else [None,None]
            for col,value in enumerate(values,1):
                cell=ws.cell(r,col,value)
                if isinstance(value,str): cell.data_type='s'
                if isinstance(value,(int,float)): cell.number_format='0.00'
    info=wb.create_sheet('Сведения'); info.append(['Режим','ДЕМОНСТРАЦИЯ — не результат OCR' if result.get('demo') else 'Результат обработки']); info.append(['Формат','AN–AO сохранены как в исходном шаблоне; категория менее 0,01% требует согласования.'])
    for idx,p in enumerate(result['profiles'],1): info.append([f'Профиль {idx}',p.get('name',p['id'])])
    wb.save(target); wb.close()
