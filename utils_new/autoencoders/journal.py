"""Indexed, compressed, resumable AE search journal; no pickle or live GUI connection."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import zlib

FILENAME = 'records.sqlite3'
FORMAT = 'sqlite-v1'


class RecordView:
    """Lazy immutable view. Each reader owns its connection, including GUI readers."""
    def __init__(self,path):
        self.path=Path(path).resolve()

    def _connect(self):
        return sqlite3.connect(self.path.as_uri()+'?mode=ro',uri=True,timeout=30)

    @staticmethod
    def _decode(payload):
        return json.loads(zlib.decompress(payload))

    def select(self,*,group=None,model=None,splits=None,visible=False):
        conditions=[];args=[]
        if group is not None:conditions.append('group_id=?');args.append(group)
        if model is not None:conditions.append('model=?');args.append(model)
        if splits is not None:
            splits=tuple(splits)
            if not splits:return
            conditions.append('split IN ('+','.join('?' for _ in splits)+')');args.extend(splits)
        if visible:conditions.append("(split!='train' OR status='error')")
        where=' WHERE '+' AND '.join(conditions) if conditions else ''
        with closing(self._connect()) as con:
            for (payload,) in con.execute('SELECT payload FROM records'+where+' ORDER BY seq',args):
                yield self._decode(payload)

    def __iter__(self):
        return self.select()

    def __len__(self):
        with closing(self._connect()) as con:
            return con.execute('SELECT count(*) FROM records').fetchone()[0]

    def __getitem__(self,index):
        if isinstance(index,slice):
            return list(self)[index]
        if index<0:index+=len(self)
        if index<0:raise IndexError(index)
        with closing(self._connect()) as con:
            row=con.execute('SELECT payload FROM records ORDER BY seq LIMIT 1 OFFSET ?',(index,)).fetchone()
        if row is None:raise IndexError(index)
        return self._decode(row[0])

    def completed_ids(self):
        with closing(self._connect()) as con:
            return {row[0] for row in con.execute("SELECT id FROM records WHERE status IN ('ok','rejected')")}


class RecordJournal(RecordView):
    def __init__(self,path):
        super().__init__(path)
        self.connection=sqlite3.connect(self.path,timeout=30,isolation_level=None)
        try:
            self.connection.execute('PRAGMA journal_mode=WAL')
            self.connection.execute('PRAGMA synchronous=NORMAL')
            self.connection.executescript("""
                CREATE TABLE IF NOT EXISTS records(
                    seq INTEGER PRIMARY KEY,
                    id TEXT NOT NULL UNIQUE,
                    group_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    split TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload BLOB NOT NULL);
                CREATE INDEX IF NOT EXISTS by_group ON records(group_id,seq);
                CREATE INDEX IF NOT EXISTS by_model_split ON records(model,split,seq);
                CREATE INDEX IF NOT EXISTS by_split_status ON records(split,status);
            """)
        except BaseException:
            self.connection.close()
            raise

    def append(self,row):
        payload=zlib.compress(json.dumps(row,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8'),3)
        self.connection.execute("""
            INSERT INTO records(id,group_id,model,split,status,payload) VALUES(?,?,?,?,?,?)
            ON CONFLICT(id) DO UPDATE SET group_id=excluded.group_id,model=excluded.model,
                split=excluded.split,status=excluded.status,payload=excluded.payload
        """,(row['id'],row['group'],row['model'],row['split'],row['status'],payload))

    def close(self):
        if self.connection is not None:
            con,self.connection=self.connection,None
            try:con.execute('PRAGMA wal_checkpoint(TRUNCATE)')
            finally:con.close()
