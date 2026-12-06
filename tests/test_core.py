from pathlib import Path
import pytest
from openpyxl import load_workbook
from infrastructure.persistence.repository import Repository
from infrastructure.computer_vision.stub import StubRecognizer, RecognitionNotConnected
from application.use_cases.process_profile import process_document
from application.services.demo import make_demo
from infrastructure.exporters.excel import export_excel
from presentation.bridge import Bridge
BASE=Path(__file__).resolve().parents[1]/'resources'

def test_import_and_reopen(tmp_path):
    repo=Repository(tmp_path); d=repo.add(BASE/'demo/section.webp'); uid=d['id']
    assert repo.path(uid).read_bytes()==(BASE/'demo/section.webp').read_bytes()
    repo.save_metadata(uid,{'notes':'тест'})
    assert Repository(tmp_path).get(uid)['metadata']['notes']=='тест'
    assert repo.get(uid)['result'] is None

def test_stub_no_fake_result(tmp_path):
    repo=Repository(tmp_path); d=repo.add(BASE/'demo/section.webp')
    with pytest.raises(RecognitionNotConnected): process_document(repo,StubRecognizer(),d['id'])
    assert repo.get(d['id'])['result'] is None

def test_demo_export(tmp_path):
    bridge=Bridge(Repository(tmp_path),BASE); uid=bridge.open_demo(); assert uid==bridge.open_demo()
    result=bridge.get_document(uid)['result']; assert result['demo']
    assert len(result['profiles'][0]['boreholes'])==6
    target=tmp_path/'export.xlsx'; export_excel(result,BASE/'demo/template.xlsx',target)
    out=load_workbook(target,data_only=True); original=load_workbook(BASE/'demo/template.xlsx',data_only=True)
    assert out.active['D5'].value==pytest.approx(original.active['D5'].value)
    assert out.active.max_column==41 and out.active.max_row==7
    assert 'ДЕМОНСТРАЦИЯ' in out['Сведения']['B1'].value

def test_fake_adapter_contract(tmp_path):
    repo=Repository(tmp_path); d=repo.add(BASE/'demo/section.webp')
    class Adapter:
        def process(self,path,metadata,progress): return {'profiles':[],'demo':False}
    process_document(repo,Adapter(),d['id']); assert repo.get(d['id'])['result']['profiles']==[]


def test_export_combines_three_profiles(tmp_path):
    result = make_demo(BASE/'demo/template.xlsx')
    wells = result['profiles'][0]['boreholes']
    result['profiles'] = [dict(id=str(i+1), name=f'Разрез {i+1}', boreholes=wells[i*2:i*2+2]) for i in range(3)]
    target = tmp_path/'combined.xlsx'
    export_excel(result, BASE/'demo/template.xlsx', target)
    out = load_workbook(target, data_only=True)
    try:
        assert out.sheetnames == ['Sheet1', 'Сведения']
        assert out.active.max_row == 7
        assert [str(out.active.cell(r,1).value) for r in range(2,8)] == [str(w['number']) for w in wells]
        assert out.active['D5'].value == pytest.approx(wells[3]['layers'][0]['bottom'])
        assert out.active.max_column == 41
    finally:
        out.close()


def test_export_preserves_duplicate_and_empty_layer_wells(tmp_path):
    result = {'profiles': [{'id':'a','boreholes':[{'number':'001','mouth':100,'layers':[]}]}, {'id':'b','boreholes':[{'number':'001','mouth':101,'layers':[]}]}]}
    target = tmp_path/'duplicates.xlsx'
    export_excel(result, BASE/'demo/template.xlsx', target)
    out = load_workbook(target, data_only=True)
    try:
        assert out.active['A2'].value == out.active['A3'].value == '001'
        assert out.active['B3'].value == 101
        assert out['Сведения']['B5'].value == '001'
    finally:
        out.close()
