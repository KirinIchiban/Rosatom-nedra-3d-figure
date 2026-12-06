import base64, io, mimetypes, threading, logging
from pathlib import Path
from PIL import Image
from application.services.demo import make_demo
from application.use_cases.process_profile import process_document
from infrastructure.exporters.excel import export_excel

class Bridge:
    def __init__(self, repository, resources, recognizer):
        self._repo=repository; self._resources=Path(resources); self._recognizer=recognizer; self._lock=threading.Lock(); self._window=None

    def list_documents(self): return self._repo.list()

    def choose_files(self):
        import webview
        paths=self._window.create_file_dialog(webview.FileDialog.OPEN,allow_multiple=True,file_types=('Растровые изображения (*.png;*.jpg;*.jpeg;*.webp;*.tif;*.tiff;*.bmp)',)) or []
        added=[]; errors=[]
        for path in paths:
            try: added.append(self._repo.add(path))
            except Exception as e: errors.append(f'{Path(path).name}: {e}')
        return dict(added=added,errors=errors)

    def open_demo(self):
        with self._lock:
            existing=next((d for d in self._repo.list() if d['demo']),None)
            doc=existing or self._repo.add(self._resources/'demo/section.webp',demo=True)
            if not self._repo.get(doc['id'])['result']:
                self._repo.save_result(doc['id'],make_demo(self._resources/'demo/template.xlsx'))
            return doc['id']

    def get_document(self, uid): return self._repo.get(uid)

    def get_image(self, uid):
        path=self._repo.path(uid)
        # Display only. Original is never changed or analyzed. TIFF/BMP get a browser-compatible preview.
        if path.suffix.lower() in {'.tif','.tiff','.bmp'}:
            with Image.open(path) as im:
                stream=io.BytesIO(); im.convert('RGB').save(stream,format='PNG'); data=stream.getvalue(); mime='image/png'
        else: data=path.read_bytes(); mime=mimetypes.guess_type(path)[0] or 'image/png'
        return f'data:{mime};base64,'+base64.b64encode(data).decode('ascii')

    def save_metadata(self,uid,metadata):
        safe={}
        for key in ('title','legend','notes','scale_x','scale_y'):
            value=metadata.get(key,'')
            if key.startswith('scale') and value not in ('',None):
                import math
                value=float(value)
                if not math.isfinite(value) or value<=0: raise ValueError('Масштаб должен быть положительным числом')
            safe[key]=value
        self._repo.save_metadata(uid,safe); return True

    def process(self,uid):
        if not self._lock.acquire(blocking=False): return dict(ok=False,message='Уже выполняется задача')
        try:
            if self._repo.get(uid)['document']['demo']: return dict(ok=False,message='Демо содержит готовые эталонные данные, распознавание не выполняется.')
            process_document(self._repo,self._recognizer,uid)
            return dict(ok=True)
        except Exception as e:
            logging.exception('Recognition failed')
            return dict(ok=False,message=f'{type(e).__name__}: {e}')
        finally: self._lock.release()

    def export(self,uid):
        import webview
        result=self._repo.get(uid)['result']
        if not result: raise ValueError('Нет результата для экспорта')
        path=self._window.create_file_dialog(webview.FileDialog.SAVE,save_filename='GeoSection_demo.xlsx' if result.get('demo') else 'GeoSection.xlsx',file_types=('Excel (*.xlsx)',))
        if not path: return None
        target=Path(path if isinstance(path,str) else path[0]); target=target.with_suffix('.xlsx') if target.suffix.lower()!='.xlsx' else target
        export_excel(result,self._resources/'demo/template.xlsx',target); return str(target)

    def get_model(self, uid, profile_id):
        from infrastructure.visualization.scene import build_scene
        result = self._repo.get(uid)['result']
        if not result:
            raise ValueError('Нет результатов распознавания')
        profile = next((p for p in result['profiles']
                        if str(p['id']) == str(profile_id)), None)
        if profile is None:
            raise ValueError('Разрез не найден')
        return build_scene(profile)

    def storage_info(self): return str(self._repo.root)

    def delete_document(self, uid):
        if not self._lock.acquire(blocking=False):
            return dict(ok=False, message='Дождитесь завершения обработки')
        try:
            warning = self._repo.delete(uid)
            return dict(ok=True, warning=warning)
        except Exception as e:
            logging.exception('Delete document failed')
            return dict(ok=False, message=str(e))
        finally:
            self._lock.release()
