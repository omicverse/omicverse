"""Compare ov.epi's surface against epione's, and date each gap.

A missing function is not automatically worth wrapping: epione is moving (the
cicero port and aceso both landed in November), and wrapping an API that is
still settling buys churn. Each gap is therefore reported with the last date
its defining module changed upstream, so the stable parts can be told from the
parts still in flight.
"""
import ast, json, pathlib, subprocess, sys, datetime as dt

EP = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "../epione")
OV = pathlib.Path("omicverse/epi")

def public_defs(path: pathlib.Path):
    """name -> file, for functions/classes a package's __init__ advertises."""
    init = path / "__init__.py"
    if not init.exists(): return {}
    try: tree = ast.parse(init.read_text(errors="replace"))
    except SyntaxError: return {}
    names, frm = set(), {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign):
            for tg in n.targets:
                if isinstance(tg, ast.Name) and tg.id == "__all__":
                    names |= {e.value for e in getattr(n.value, "elts", [])
                              if isinstance(e, ast.Constant) and isinstance(e.value, str)}
        if isinstance(n, ast.ImportFrom) and n.module:
            for a in n.names:
                if a.name != "*":
                    nm = a.asname or a.name
                    names.add(nm); frm[nm] = n.module
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not n.name.startswith("_"): names.add(n.name)
    return {n: frm.get(n, "") for n in names if not n.startswith("_")}

def ov_names(mod: str):
    out = set()
    for p in (OV / f"{mod}.py", OV / mod / "__init__.py"):
        if not p.exists(): continue
        try: t = ast.parse(p.read_text(errors="replace"))
        except SyntaxError: continue
        for n in ast.walk(t):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) \
               and not n.name.startswith("_"):
                out.add(n.name)
            if isinstance(n, ast.Assign):
                for tg in n.targets:
                    if isinstance(tg, ast.Name) and tg.id == "__all__":
                        out |= {e.value for e in getattr(n.value, "elts", [])
                                if isinstance(e, ast.Constant) and isinstance(e.value, str)}
    return out

def last_touched(rel: str):
    try:
        d = subprocess.run(["git", "-C", str(EP), "log", "-1", "--format=%ad",
                            "--date=short", "--", rel],
                           capture_output=True, text=True, timeout=30).stdout.strip()
        return d or "?"
    except Exception:
        return "?"

pkg = EP / "epione"
mods = sorted(p.name for p in pkg.iterdir() if p.is_dir() and (p/"__init__.py").exists())
report = {}
for m in mods:
    e = public_defs(pkg / m)
    o = ov_names(m)
    missing = sorted(set(e) - o)
    report[m] = {
        "epione": len(e), "ov": len(o), "missing": missing,
        "has_adapter": bool(o),
        "upstream_last_change": last_touched(f"epione/{m}"),
    }
json.dump(report, open("epi_coverage.json", "w"), indent=1)

print(f'{"module":<12}{"epione":>7}{"ov.epi":>7}{"gap":>5}  {"upstream":>10}  status')
print("-" * 62)
for m, r in sorted(report.items(), key=lambda kv: -len(kv[1]["missing"])):
    st = "no adapter" if not r["has_adapter"] else ("complete" if not r["missing"] else "partial")
    print(f'{m:<12}{r["epione"]:>7}{r["ov"]:>7}{len(r["missing"]):>5}  '
          f'{r["upstream_last_change"]:>10}  {st}')
tot = sum(len(r["missing"]) for r in report.values())
print(f'\ntotal unwrapped public names: {tot}')
