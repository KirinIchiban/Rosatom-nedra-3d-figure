from pathlib import Path
from platformdirs import user_data_path
import webview
from infrastructure.persistence.repository import Repository
from presentation.bridge import Bridge

BASE=Path(__file__).resolve().parent

def main():
    repository=Repository(user_data_path('GeoSection',appauthor=False))
    api=Bridge(repository,BASE/'resources')
    window=webview.create_window('GeoSection | Рабочая станция геолога',str(BASE/'presentation/frontend/index.html'),js_api=api,width=1450,height=900,min_size=(1000,650))
    api._window=window
    webview.start(gui='edgechromium' if __import__('sys').platform=='win32' else None,debug=False)

if __name__=='__main__': main()
