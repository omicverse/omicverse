"""Compare every explicitly wrapped ov.epi function against epione's signature.

Most wrappers forward *args/**kwargs and cannot drift. The ones that name
parameters can: if upstream renames or drops one, the wrapper still accepts the
old name and fails at the call, or silently forwards a keyword epione no longer
has. Those are the ones worth finding.
"""
import ast, pathlib, sys, re

EP = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "../epione") / "epione"
OV = pathlib.Path("omicverse/epi")

def sig(fn: ast.AST):
    a = fn.args
    pos = [x.arg for x in a.posonlyargs] + [x.arg for x in a.args]
    return {"pos": pos, "kwonly": [x.arg for x in a.kwonlyargs],
            "vararg": bool(a.vararg), "kwarg": bool(a.kwarg),
            "ndefault": len(a.defaults)}

def index(pkg: pathlib.Path):
    """Every top-level def/class in a package, by name."""
    out = {}
    for p in pkg.rglob("*.py"):
        try: t = ast.parse(p.read_text(errors="replace"))
        except SyntaxError: continue
        for n in t.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.setdefault(n.name, []).append((p, sig(n)))
            elif isinstance(n, ast.ClassDef):
                out.setdefault(n.name, []).append((p, None))
    return out

up = index(EP)
problems, checked, passthrough = [], 0, 0

for f in sorted(OV.glob("*.py")):
    if f.name.startswith("_"): continue
    try: t = ast.parse(f.read_text())
    except SyntaxError: continue
    src = f.read_text()
    for n in t.body:
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)): continue
        if n.name.startswith("_"): continue
        s = sig(n)
        # a pure *args/**kwargs forwarder cannot drift
        if s["vararg"] and s["kwarg"] and not s["pos"] and not s["kwonly"]:
            passthrough += 1; continue
        cands = up.get(n.name)
        if not cands:
            problems.append((f.name, n.name, n.lineno, "no epione function of this name"))
            continue
        _, us = cands[0]
        if us is None: continue           # class
        checked += 1
        named = [p for p in s["pos"] if p not in ("self", "cls")]
        unknown = [p for p in named if p not in us["pos"] and p not in us["kwonly"]
                   and not us["kwarg"]]
        if unknown:
            problems.append((f.name, n.name, n.lineno,
                             f"parameter(s) {unknown} not in epione signature "
                             f"{us['pos'] + us['kwonly']}"))
        # a required upstream parameter the wrapper neither names nor forwards
        req = us["pos"][: len(us["pos"]) - us["ndefault"]]
        if not s["vararg"] and not s["kwarg"]:
            miss = [p for p in req if p not in named]
            if miss:
                problems.append((f.name, n.name, n.lineno,
                                 f"does not accept required upstream parameter(s) {miss}"))

print(f"explicit wrappers compared: {checked} | pure *args/**kwargs forwarders: {passthrough}")
if not problems:
    print("no signature mismatches found")
else:
    print(f"\n{len(problems)} finding(s):")
    for fn, name, line, why in problems:
        print(f"  {fn}:{line}  {name}()")
        print(f"      {why}")
