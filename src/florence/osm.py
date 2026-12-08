"""Read an OpenStreetMap .osm XML file and turn it into shapely geometries in model millimetres.

At 1:1000, one metre in UTM equals one millimetre on the print, so the model frame is
UTM metres shifted so that the panel (or tile) centre is the origin, divided by scale/1000.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from pyproj import Transformer
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import linemerge, polygonize, unary_union


@dataclass
class Feature:
    osm_id: str
    tags: dict
    geom: object  # shapely geometry in model mm
    kind: str = ""  # building, highway, water, green, wall, bridge


@dataclass
class OsmData:
    features: list[Feature] = field(default_factory=list)

    def of(self, kind: str) -> list[Feature]:
        return [f for f in self.features if f.kind == kind]


def classify(tags: dict) -> str:
    if tags.get("barrier") == "city_wall" or tags.get("historic") == "city_wall":
        return "wall"
    if "building:part" in tags and "building" not in tags:
        return "building_part"  # kept for landmark modelling, not for generic houses
    if "building" in tags and tags["building"] != "no":
        return "building"
    if tags.get("natural") == "water" or tags.get("waterway") == "riverbank" or tags.get("water") == "river":
        return "water"
    if tags.get("leisure") in ("garden", "park") or tags.get("landuse") in (
        "grass", "meadow", "farmland", "orchard", "vineyard", "forest", "allotments", "village_green"):
        return "green"
    if tags.get("place") == "square" or (tags.get("highway") == "pedestrian" and
                                          (tags.get("area") == "yes" or tags.get("type") == "multipolygon")):
        return "square"
    if tags.get("man_made") == "bridge":
        return "bridge"
    if tags.get("waterway") == "river":
        return "waterway"
    if "highway" in tags:
        return "highway"
    return ""


class Projector:
    def __init__(self, crs: str, center_lon: float, center_lat: float, scale: float):
        self.t = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        self.cx, self.cy = self.t.transform(center_lon, center_lat)
        self.k = 1000.0 / scale  # metres -> mm

    def __call__(self, lon: float, lat: float) -> tuple[float, float]:
        x, y = self.t.transform(lon, lat)
        return ((x - self.cx) * self.k, (y - self.cy) * self.k)


def _rings_to_polygons(outer: list[list], inner: list[list]):
    outers = list(polygonize(linemerge([LineString(r) for r in outer if len(r) > 1])))
    inners = list(polygonize(linemerge([LineString(r) for r in inner if len(r) > 1]))) if inner else []
    if not outers:
        return None
    shape = unary_union(outers)
    if inners:
        shape = shape.difference(unary_union(inners))
    return shape


def load_osm(path: str, proj: Projector) -> OsmData:
    root = ET.parse(path).getroot()
    nodes = {n.get("id"): proj(float(n.get("lon")), float(n.get("lat"))) for n in root.iter("node")}
    ways = {}
    data = OsmData()
    for w in root.iter("way"):
        refs = [nd.get("ref") for nd in w.iter("nd")]
        pts = [nodes[r] for r in refs if r in nodes]
        ways[w.get("id")] = pts
        tags = {t.get("k"): t.get("v") for t in w.iter("tag")}
        kind = classify(tags)
        if not kind or len(pts) < 2:
            continue
        closed = refs[0] == refs[-1] and len(pts) >= 4
        if kind in ("building", "water", "green", "bridge", "square") and closed:
            geom = Polygon(pts).buffer(0)
        elif kind in ("highway", "wall", "waterway"):
            geom = LineString(pts)
        else:
            continue
        if not geom.is_empty:
            data.features.append(Feature("w" + w.get("id"), tags, geom, kind))
    for r in root.iter("relation"):
        tags = {t.get("k"): t.get("v") for t in r.iter("tag")}
        kind = classify(tags)
        if kind not in ("building", "water", "green", "square") or tags.get("type") not in ("multipolygon", "building"):
            continue
        outer, inner = [], []
        for m in r.iter("member"):
            if m.get("type") != "way" or m.get("ref") not in ways:
                continue
            (inner if m.get("role") == "inner" else outer).append(ways[m.get("ref")])
        geom = _rings_to_polygons(outer, inner)
        if geom is not None and not geom.is_empty:
            data.features.append(Feature("r" + r.get("id"), tags, geom.buffer(0), kind))
    return data


def polygons(geom) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)]
