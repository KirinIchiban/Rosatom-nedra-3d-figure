from openpyxl import load_workbook
from application.dto.result import validate_result

def make_demo(template):
    book=load_workbook(template,data_only=True); sheet=book.active
    wells=[]
    # Approximate hand-read display anchors for bundled section only; not recognition.
    xs=[0,50,111,148,209,301]; px=[267,434,637,762,970,1275]
    tops=[218,205,190,170,160,141]; bottoms=[520,555,532,522,500,435]
    depths=[89.5,104.4,101.1,103.7,100.1,85.6]
    for j,row in enumerate(list(sheet.values)[1:]):
        number,mouth,water=row[:3]; layers=[]; top=mouth
        scale=depths[j]/(bottoms[j]-tops[j])
        for i in range(3,39,2):
            if row[i] is None: continue
            bottom=float(row[i]); y=tops[j]+(mouth-bottom)/scale
            layers.append(dict(id=str((i-3)//2+1),bottom=bottom,lithology=str(row[i+1]),source=dict(point=[px[j],y],mouth_pixel=tops[j],bottom_pixel=y,scale_y=scale,mouth=mouth,kind='demo_estimate',note='Значение из эталонного XLSX; точка приблизительно восстановлена для демонстрации, не измерена алгоритмом.')))
            top=bottom
        wells.append(dict(id=str(number),number=str(number),mouth=mouth,water=water,depth=depths[j],x=xs[j],y=0,layers=layers,ore_template=list(row[39:41])))
    book.close()
    return validate_result(dict(schema_version=1,demo=True,coordinate_note='X — приблизительные расстояния вдоль профиля; Y=0 условно. Объём между скважинами не интерполирован.',profiles=[dict(id='4',name='Поисковая линия 4',bbox=[90,100,1450,740],boreholes=wells)]))
