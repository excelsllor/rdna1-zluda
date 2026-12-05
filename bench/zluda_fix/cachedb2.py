import os, sqlite3, datetime
p = os.path.join(os.environ['LOCALAPPDATA'], 'zluda', 'ComputeCache', 'zluda2.db')
c = sqlite3.connect('file:' + p.replace('\\', '/') + '?mode=ro', uri=True)
cols = [d[1] for d in c.execute('pragma table_info("modules")')]
print(cols)
rows = list(c.execute('select id, hash, zluda_version, device, length(binary), last_access, backend_key from modules order by id desc limit 12'))
for r in rows:
    print(r[0], r[1][:12], r[2][:10], r[3], r[4], r[5], (r[6] or '')[:90])
print('total modules', c.execute('select count(*) from modules').fetchone()[0],
      'bytes', c.execute('select sum(length(binary)) from modules').fetchone()[0])
