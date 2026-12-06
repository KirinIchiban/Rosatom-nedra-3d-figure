import json, sqlite3, shutil, uuid
from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager
from PIL import Image
from domain.entities.document import Document

class Repository:
    def __init__(self, root):
        self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True)
        self.originals = self.root / 'originals'; self.originals.mkdir(exist_ok=True)
        with self.connect() as c:
            c.execute('CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY, info TEXT NOT NULL, metadata TEXT NOT NULL, result TEXT)')

    @contextmanager
    def connect(self):
        c = sqlite3.connect(self.root / 'workspace.sqlite3', timeout=15)
        try:
            with c: yield c
        finally: c.close()

    def add(self, source, demo=False):
        source = Path(source)
        if source.suffix.lower() not in {'.jpg','.jpeg','.png','.webp','.tif','.tiff','.bmp'}:
            raise ValueError('Поддерживаются JPG, PNG, WEBP, TIFF, BMP')
        with Image.open(source) as im:
            width,height = im.size
            if getattr(im,'n_frames',1)>1: raise ValueError('Многостраничный TIFF пока не поддерживается')
            im.verify()
        uid = uuid.uuid4().hex; filename = uid + source.suffix.lower()
        doc = Document(uid, source.name, filename, width, height, datetime.now(timezone.utc).isoformat(), demo)
        dst = self.originals / filename
        try:
            shutil.copy2(source, dst)
            with self.connect() as c:
                c.execute('INSERT INTO documents VALUES(?,?,?,NULL)',(uid,json.dumps(doc.to_dict(),ensure_ascii=False),'{}'))
        except Exception:
            dst.unlink(missing_ok=True); raise
        return doc.to_dict()

    def list(self):
        with self.connect() as c:
            return [dict(json.loads(info), has_result=bool(result)) for info,result in c.execute('SELECT info,result FROM documents ORDER BY rowid DESC')]

    def get(self, uid):
        with self.connect() as c:
            row = c.execute('SELECT info,metadata,result FROM documents WHERE id=?',(uid,)).fetchone()
        if not row: raise ValueError('Документ не найден')
        return dict(document=json.loads(row[0]), metadata=json.loads(row[1]), result=json.loads(row[2]) if row[2] else None)

    def path(self, uid):
        return self.originals / self.get(uid)['document']['file_name']

    def save_metadata(self, uid, metadata):
        self.get(uid)
        with self.connect() as c: c.execute('UPDATE documents SET metadata=? WHERE id=?',(json.dumps(metadata,ensure_ascii=False),uid))

    def save_result(self, uid, result):
        self.get(uid)
        with self.connect() as c: c.execute('UPDATE documents SET result=? WHERE id=?',(json.dumps(result,ensure_ascii=False,allow_nan=False),uid))

    def delete(self, uid):
        # Only a managed copy can be removed; never the user's source file.
        with self.connect() as c:
            row = c.execute('SELECT info FROM documents WHERE id=?', (uid,)).fetchone()
            if not row:
                raise ValueError('Документ не найден')
            name = json.loads(row[0])['file_name']
            path = self.originals / name
            if (path.name != name or path.is_symlink() or
                    path.resolve().parent != self.originals.resolve()):
                raise ValueError('Недопустимый путь к локальной копии')
            c.execute('DELETE FROM documents WHERE id=?', (uid,))
        try:
            path.unlink(missing_ok=True)
        except OSError:
            return 'Запись удалена, но локальную копию удалить не удалось.'
        return ''
