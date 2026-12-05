import os, sqlite3, sys
p = os.path.join(os.environ['LOCALAPPDATA'], 'zluda', 'ComputeCache', 'zluda2.db')
c = sqlite3.connect('file:' + p.replace('\\', '/') + '?mode=ro', uri=True)
tables = [r[0] for r in c.execute("select name from sqlite_master where type='table'")]
print('tables:', tables)
for t in tables:
    print(t, c.execute('select count(*) from "%s"' % t).fetchone()[0])
try:
    rows = list(c.execute('select * from module_cache order by rowid desc limit 8'))
    print('recent rows:', [(r[0][:16], len(r[-1]) if isinstance(r[-1], bytes) else r[-1]) for r in rows])
except Exception as e:
    print('detail failed:', e)
    for t in tables:
        print(t, [d[1] for d in c.execute('pragma table_info("%s")' % t)])
