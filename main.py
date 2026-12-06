from pathlib import Path
from platformdirs import user_data_path
import webview
import sys
import logging
from infrastructure.persistence.repository import Repository
from presentation.bridge import Bridge
from infrastructure.computer_vision.adapter import PipelineRecognizer

BASE=Path(__file__).resolve().parent

def main():
    repository=Repository(user_data_path('GeoSection',appauthor=False))
    log_path=repository.root / 'geosection.log'
    logging.basicConfig(filename=str(log_path), encoding='utf-8', level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    # PyInstaller --windowed may leave stdout/stderr unset; OCR uses console output.
    if sys.stdout is None: sys.stdout=open(log_path, 'a', encoding='utf-8', buffering=1)
    if sys.stderr is None: sys.stderr=open(log_path, 'a', encoding='utf-8', buffering=1)
    api=Bridge(repository,BASE/'resources',recognizer=PipelineRecognizer())
    window=webview.create_window('GeoSection | Рабочая станция геолога',str(BASE/'presentation/frontend/index.html'),js_api=api,width=1450,height=900,min_size=(1000,650))
    api._window=window
    webview.start(gui='edgechromium' if __import__('sys').platform=='win32' else None,debug=False)

if __name__=='__main__': main()
