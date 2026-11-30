"""Uniformly rescale a CadQuery program by multiplying its length literals by k (angles, counts and directions kept).

Used to turn verified CadQuery programs into programs at varied sizes in mm for dimensioned drawings (--size 10 500,
log-uniform longest side). `scale_and_check` verifies the result: it must build, and its bounding box and volume must
equal k and k^3 times the original's (within 1 % / 3 %).
"""
import io
import sys
import tokenize

import numpy as np

# (call, positional index) whose direct number is an angle or count (not a length)
KEEP_POS = {("rotate", 2), ("revolve", 0), ("polarArray", 1), ("polarArray", 2), ("polarArray", 3),
            ("rarray", 2), ("rarray", 3), ("polygon", 0), ("rect", 2), ("slot2D", 2), ("trapezoid", 2),
            ("trapezoid", 3), ("cskHole", 2), ("Location", 1), ("rotateAboutCenter", 1),
            ("parray", 1), ("parray", 2), ("parray", 3), ("regularPolygon", 1), ("regularPolygon", 2),
            ("slot", 2), ("makeCylinder", 4), ("makeCone", 5), ("twistExtrude", 1)}
# (call, positional index) whose entire subtree (nested tuples / Vector(...)) is angles or unit direction vectors
KEEP_SUBTREE_POS = {("makeCylinder", 3), ("makeCone", 4), ("Plane", 1), ("Plane", 2), ("transformed", 0)}
KEEP_KW = {"angle", "angleDegrees", "rotate", "xDir", "normal", "dir", "axisStart_dir", "nSides", "count", "angle1",
           "angle2", "startAngle", "endAngle", "taper", "mode", "tol"}


def _next_sig(toks, idx):
    """Next non-whitespace/newline/comment token after idx, or None."""
    j = idx + 1
    while j < len(toks) and toks[j].type in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
                                             tokenize.COMMENT):
        j += 1
    return j if j < len(toks) else None


def _prev_sig(toks, idx):
    """Previous non-whitespace/newline/comment token before idx, or None."""
    j = idx - 1
    while j >= 0 and toks[j].type in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
                                      tokenize.COMMENT):
        j -= 1
    return j if j >= 0 else None


def scale_code(code, k):
    toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
    out = []
    stack = []                      # entries: [name, arg_index, current_keyword, keep_whole_subtree]
    prev_name = None
    i = 0
    while i < len(toks):
        t = toks[i]
        s = t.string
        if t.type == tokenize.OP and s in "([{":
            kw = stack[-1][2] if stack else None
            pos_sub = bool(stack and (stack[-1][0], stack[-1][1]) in KEEP_SUBTREE_POS)
            parent_keep = bool(stack and (stack[-1][3] or kw in KEEP_KW or pos_sub))
            stack.append([prev_name if s == "(" else None, 0, None, parent_keep])
        elif t.type == tokenize.OP and s in ")]}":
            if stack:
                stack.pop()
        elif t.type == tokenize.OP and s == "," and stack:
            stack[-1][1] += 1
            stack[-1][2] = None
        elif t.type == tokenize.OP and s == "=" and stack:
            p = _prev_sig(toks, i)
            if p is not None and toks[p].type == tokenize.NAME:
                stack[-1][2] = toks[p].string
        elif t.type == tokenize.NUMBER:
            top = stack[-1] if stack else [None, -1, None, False]
            p = _prev_sig(toks, i)
            nx = _next_sig(toks, i)
            nx2 = _next_sig(toks, nx) if nx is not None else None
            # Do not double-scale `a * b` or `x * 2` (number after `*`, `/`, `//`, `%`, `**`),
            # and do not scale scalar coefficients `2 * var` where `var` itself was scaled at assignment.
            after_mul_div = p is not None and toks[p].type == tokenize.OP and toks[p].string in ("*", "/", "//", "%", "**")
            before_var_mul = (nx is not None and toks[nx].type == tokenize.OP and toks[nx].string == "*"
                              and nx2 is not None and toks[nx2].type == tokenize.NAME)
            keep = (top[3] or top[2] in KEEP_KW or (top[0], top[1]) in KEEP_POS
                    or (top[0], top[1]) in KEEP_SUBTREE_POS or after_mul_div or before_var_mul)
            if not keep and "j" not in s.lower():
                v = float(s) * k
                s = f"{v:.6g}" if abs(v) >= 1 else f"{v:.5g}"
                t = t._replace(string=s)
        if t.type == tokenize.NAME:
            prev_name = s
        elif not (t.type == tokenize.OP and s == "."):
            prev_name = None
        out.append(t)
        i += 1
    return tokenize.untokenize(out)


def scale_and_check(code, k, tol=0.01):
    """-> scaled code, or None when it does not build or its box is not k times the original's."""
    from mm.cadquery_io import run_cadquery
    a = run_cadquery(code)
    if a is None:
        return None
    try:
        b_code = scale_code(code, k)
    except (tokenize.TokenError, IndentationError):
        return None
    b = run_cadquery(b_code)
    if b is None:
        return None
    ba, bb = a.BoundingBox(), b.BoundingBox()
    for x, y in ((ba.xlen, bb.xlen), (ba.ylen, bb.ylen), (ba.zlen, bb.zlen)):
        if abs(y - k * x) > tol * k * max(ba.xlen, ba.ylen, ba.zlen):
            return None
    if abs(b.Volume() - k ** 3 * a.Volume()) > 3 * tol * k ** 3 * a.Volume():
        return None
    return b_code


def _job(args):
    code, k = args
    return scale_and_check(code, k)


def _job_size(args):
    """Rescale to a target longest side: (code, target mm, nice factors or None) -> (code, k) or None."""
    code, target, nice = args
    from mm.cadquery_io import run_cadquery
    s = run_cadquery(code)
    if s is None:
        return None
    b = s.BoundingBox()
    L = max(b.xlen, b.ylen, b.zlen)
    if L <= 1e-6:
        return None
    k = target / L
    if nice:                                         # a round factor near it keeps printed values short
        k = min(nice, key=lambda f: abs(np.log(f / k)))
    c = scale_and_check(code, k)
    return (c, k) if c else None


def main():
    import argparse
    import os
    import random
    import pandas as pd
    from pebble import ProcessPool
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from mm.sysutil import usable_cpus
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True, help="parquet with uid, code (rows with '@' in source are aug copies and skipped)")
    ap.add_argument("--factors", type=float, nargs="+", default=None,
                    help="fixed factors, one drawn per program (default: --size)")
    ap.add_argument("--size", type=float, nargs=2, default=[10.0, 500.0],
                    help="longest side drawn log-uniform in [lo, hi] mm; half the parts snap to a round factor")
    ap.add_argument("--prefix", default="", help="prepended to uids")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    T = pd.read_parquet(a.targets)
    if "source" in T:
        T = T[~T.source.astype(str).str.contains("@")].reset_index(drop=True)   # skip render-augmented copies
    rng = random.Random(a.seed)
    nice = [0.05, 0.1, 0.2, 0.25, 0.5, 0.75, 1.25, 1.5, 2, 2.5, 3, 4, 5]
    if a.factors:
        jobs = [(_job, (c, rng.choice(a.factors))) for c in T.code]
    else:
        lo, hi = np.log(a.size[0]), np.log(a.size[1])
        jobs = [(_job_size, (c, float(np.exp(rng.uniform(lo, hi))), nice if rng.random() < 0.5 else None))
                for c in T.code]
    rows = []
    with ProcessPool(max_workers=usable_cpus(), max_tasks=200) as pool:
        futs = [pool.schedule(fn, args=(x,), timeout=120) for fn, x in jobs]
        for u, (fn, x), f in zip(T.uid, jobs, futs):
            try:
                r = f.result()
            except Exception:  # noqa: BLE001
                r = None
            if r is None:
                continue
            c, k = (r, x[1]) if fn is _job else r
            rows.append({"uid": a.prefix + str(u).replace("/", "_"), "code": c, "factor": k})
    pd.DataFrame(rows).to_parquet(a.out)
    print(f"[scale] {len(rows)} of {len(T)} programs rescaled", flush=True)


if __name__ == "__main__":
    main()
