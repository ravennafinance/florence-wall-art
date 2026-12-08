"""Write a 3MF where all colour roles are parts of ONE object.

Bambu Studio / OrcaSlicer import a 3MF object made of components as a single object with
several parts. Each part can get its own filament, and parts that touch don't trigger the
"gcode path conflict" or "floating regions" warnings that separate objects do.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import trimesh

CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>"""

RELS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>"""


def _mesh_xml(oid: int, name: str, m: trimesh.Trimesh) -> str:
    v = np.asarray(m.vertices, dtype=np.float64)
    f = np.asarray(m.faces, dtype=np.int64)
    verts = "\n".join(f'<vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>' for x, y, z in v)
    tris = "\n".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in f)
    return (f'<object id="{oid}" name="{name}" type="model"><mesh><vertices>\n{verts}\n</vertices>'
            f'<triangles>\n{tris}\n</triangles></mesh></object>')


def write(path: str | Path, parts: dict[str, trimesh.Trimesh], name: str = "piece") -> None:
    objs, comps = [], []
    for i, (n, m) in enumerate(parts.items(), start=1):
        objs.append(_mesh_xml(i, n, m))
        comps.append(f'<component objectid="{i}"/>')
    aid = len(objs) + 1
    model = ('<?xml version="1.0" encoding="UTF-8"?>\n'
             '<model unit="millimeter" xml:lang="en-US" '
             'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n<resources>\n'
             + "\n".join(objs)
             + f'\n<object id="{aid}" name="{name}" type="model"><components>{"".join(comps)}</components></object>\n'
             f'</resources>\n<build><item objectid="{aid}"/></build>\n</model>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", RELS)
        z.writestr("3D/3dmodel.model", model)


def check(path: str | Path) -> dict[str, bool]:
    """Re-read a written 3MF and report, per part, whether every edge has exactly two faces."""
    import re
    from collections import Counter
    txt = zipfile.ZipFile(path).read("3D/3dmodel.model").decode()
    out = {}
    for name, body in re.findall(r'<object id="\d+" name="([^"]+)" type="model"><mesh>(.*?)</mesh>', txt, re.S):
        tris = np.array(re.findall(r'v1="(\d+)" v2="(\d+)" v3="(\d+)"', body), dtype=np.int64)
        e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
        out[name] = set(Counter(map(tuple, e)).values()) == {2}
    return out
