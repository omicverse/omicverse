"""Build the standalone local file: data, model and map inlined, no fetch."""
import sys, pathlib
P = pathlib.Path(sys.argv[1]); OUT = pathlib.Path(sys.argv[2])
html  = (P/"index.html").read_text()
app   = (P/"app.js").read_text()
data  = (P/"data.js").read_text()
model = (P/"model.pdb").read_text()
cube  = (P/"map.cube").read_text()
for name, blob in (("model", model), ("cube", cube)):
    assert "</script" not in blob.lower(), name
app = app.replace('''Promise.all([fetch("model.pdb.txt").then(r=>r.text()),
             fetch("map.cube.txt").then(r=>r.text()).catch(()=>null)])
  .then(([m,c]) => boot(m,c))
  .catch(e => { loadingEl.textContent = "could not load: " + e.message; });''',
'''boot(document.getElementById("model").textContent,
     document.getElementById("cube").textContent);''')
html = html.replace('<script src="data.js"></script>', "")
html = html.replace('<script src="app.js"></script>', "")
head = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n')
inline = (f'<script>{data}</script>\n'
          f'<script type="text/plain" id="model">{model}</script>\n'
          f'<script type="text/plain" id="cube">{cube}</script>\n')
i = html.index('<div class="shell">')
OUT.write_text(head + html[:i] + "</head>\n<body>\n" + inline + html[i:]
               + f"\n<script>{app}</script>\n</body>\n</html>\n")
print(f"{OUT.name}  {OUT.stat().st_size//1024} KB")
