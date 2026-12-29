"""Stream the remaining downloads to disk in chunks, with progress on disk.

The first attempt read 131 MB into memory and died without a trace; this one
writes as it goes and records what it did, so a failure is visible.
"""
import urllib.request, ssl, certifi, gzip, sys, pathlib, hashlib, time, json
D = pathlib.Path("data"); ctx = ssl.create_default_context(cafile=certifi.where())
PROG = pathlib.Path("fetch2.progress")
def note(s):
    PROG.open("a").write(s + "\n"); print(s, flush=True)
EID, NUM, PDB = "EMD-67797", "67797", "21li"
# three mirrors: EBI refused the connection once already, so do not depend on it
BASES = [f"https://ftp.ebi.ac.uk/pub/databases/emdb/structures/{EID}",
         f"https://files.wwpdb.org/pub/emdb/structures/{EID}",
         f"https://ftp.pdbj.org/pub/emdb/structures/{EID}"]
jobs = [(f"other/emd_{NUM}_half_map_2.map.gz", "half2.map"),
        (f"map/emd_{NUM}.map.gz",              "full.map")]

def open_any(path):
    last = None
    for attempt in range(3):
        for b in BASES:
            try:
                return urllib.request.urlopen(f"{b}/{path}", context=ctx, timeout=120)
            except Exception as e:
                last = e; note(f"    {b.split('/')[2]} attempt {attempt+1}: {type(e).__name__}")
        time.sleep(5 * (attempt + 1))
    raise last
for path, name in jobs:
    out = D / name
    if out.exists() and out.stat().st_size > 1e6:
        note(f"{name}: cached {out.stat().st_size/1e6:.0f} MB"); continue
    tmp = D / (name + ".gz.part"); t0 = time.time(); h = hashlib.sha256(); n = 0
    with open_any(path) as r, open(tmp, "wb") as fh:
        total = int(r.headers.get("Content-Length", 0))
        while True:
            b = r.read(1 << 20)
            if not b: break
            fh.write(b); h.update(b); n += len(b)
            if n % (20 << 20) < (1 << 20):
                note(f"  {name}: {n/1e6:.0f}/{total/1e6:.0f} MB")
    note(f"{name}: downloaded {n/1e6:.0f} MB in {time.time()-t0:.0f}s sha {h.hexdigest()[:16]}")
    with gzip.open(tmp, "rb") as gz, open(out, "wb") as fh:
        while True:
            b = gz.read(1 << 22)
            if not b: break
            fh.write(b)
    tmp.unlink()
    note(f"{name}: unpacked {out.stat().st_size/1e6:.0f} MB")
cif = D / f"{PDB}.cif"
if not cif.exists():
    raw = urllib.request.urlopen(f"https://files.rcsb.org/download/{PDB.upper()}.cif.gz",
                                 context=ctx, timeout=120).read()
    cif.write_text(gzip.decompress(raw).decode()); note(f"{PDB}.cif: {cif.stat().st_size/1e3:.0f} KB")
json.dump({"emdb": EID, "pdb": PDB, "pixel_A": 0.85, "box": 320,
           "title": "human vesicular GABA/glycine transporter (VGAT/VIAAT)"},
          open(D/"meta.json","w"), indent=1)
note("ALLDONE")
