"""Small additions to the CadQuery namespace our programs run in (training data, rewards, inference).

near(p, ...) - selector for the edge (or face) truly closest to each given point. CadQuery's own
NearestToPointSelector compares object *centres*, so a circular edge (centre = circle centre) can never be picked by
pointing at it; this one measures the real distance from the point to the edge. Several points select several edges:
    r = cq.Workplane('XY').box(100, 60, 20).edges(near((50, 30, 0), (-50, 30, 0))).fillet(5)
"""
import re

NEAR_SRC = """class _Near(cq.Selector):
    def __init__(self, *points):
        self.points = [cq.Vertex.makeVertex(*map(float, p)) for p in points]

    def filter(self, objectList):
        objs = list(objectList)
        if not objs:
            return []
        out = []
        for v in self.points:
            best = min(objs, key=lambda o: o.distance(v))
            if best not in out:
                out.append(best)
        return out


def near(*points):
    return _Near(*points)
"""


def namespace():
    import cadquery as cq
    ns = {"cq": cq}
    exec(NEAR_SRC, ns)
    return {"cq": cq, "near": ns["near"]}


def make_standalone(code: str) -> str:
    """Inline `near()` if `code` calls it, so the returned script runs in plain Python / CQ-editor without `mm`."""
    if not code or not re.search(r"\bnear\s*\(", code) or re.search(r"\bdef\s+near\s*\(", code):
        return code
    lines = code.splitlines()
    ins = 0
    for i, ln in enumerate(lines):
        if ln.strip().startswith(("import cadquery", "from cadquery")):
            ins = i + 1
    if ins == 0:
        lines.insert(0, "import cadquery as cq")
        ins = 1
    return "\n".join(lines[:ins] + [NEAR_SRC.rstrip()] + lines[ins:]) + ("\n" if code.endswith("\n") else "")
