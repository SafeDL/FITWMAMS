"""Draw a static, metric map for the two or three synchronized ADS views."""

from collections import defaultdict
from functools import lru_cache
from itertools import pairwise
from xml.etree import ElementTree

import numpy as np
import shapely
from PIL import Image, ImageColor, ImageDraw, ImageFilter
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize

from ads.comparison.paired_replays import road_graph
from hierarchical_world_model.exid_ind.replay.opendrive_check import reference_poses
from process_dataset.exid_ind.lanelet_graph import tags
from process_dataset.rounD.road import MAP
from process_dataset.shared.geometry import read_lanelet2

SCALE = 2
ROAD = "#A9B6C2"
PAINT = "#FCFDFC"
SHOULDER = "#BBC4C7"
VERGE = "#DFE8DC"
PAVING = "#E4E3DC"
ISLAND = "#C2D6C1"
SURFACES = {
    "walkway",
    "emergency_lane",
    "parking",
    "building",
    "traffic_island",
    "vegetation",
    "bicycle_lane",
    "bus_lane",
    "park",
    "keepout",
    "play_street",
    "intersection",
}
RAIL = {"GuardRail", "GuardRail02", "BridgeRailing", "FShapeBarrier", "ConstantSlopeBarrier"}
GORE = {"ChevronRegion", "StripedRegion"}
ARROW = "stencil_arrow_"


def parts(shape, kind):
    if shape.is_empty:
        return
    if shape.geom_type == kind:
        yield shape
    elif hasattr(shape, "geoms"):
        for part in shape.geoms:
            yield from parts(part, kind)


def paired_bounds(a, b):
    if np.linalg.norm(a[0] - b[-1]) + np.linalg.norm(a[-1] - b[0]) < np.linalg.norm(
        a[0] - b[0]
    ) + np.linalg.norm(a[-1] - b[-1]):
        b = b[::-1]
    return a, b


def location(domain, metadata):
    if domain == "rounD":
        return MAP, (301221.3650, 5641501.3410)
    spec = road_graph(domain, metadata).spec
    return spec.path, spec.origin


def junction_center(domain, metadata, midpoint):
    layers, _, _ = features(*location(domain, metadata))
    if domain == "rounD":
        anchor = max(parts(layers["traffic_island"], "Polygon"), key=lambda p: p.area)
    else:
        anchor = min(
            parts(layers["intersection"], "Polygon"),
            key=lambda p: np.linalg.norm(np.array(p.centroid.coords[0]) - midpoint),
        )
    return np.array(anchor.centroid.coords[0])


@lru_cache(maxsize=16)
def features(path, origin):
    """Keep road paint distinct from routing lines and pedestrian right-of-way."""
    nodes, ways, relations = read_lanelet2(path, origin=origin)
    attrs = {int(el.get("id")): tags(el) for el in ElementTree.parse(path).getroot().findall("way")}

    def points(key):
        return np.array([nodes[j] for j in ways[key]])

    layers = defaultdict(list)
    zebra = []
    for relation in relations:
        info = tags(relation)
        group, role = info.get("type"), info.get("subtype")
        if role not in SURFACES and role != "crosswalk":
            continue
        refs = defaultdict(list)
        for member in relation.findall("member"):
            if member.get("type") == "way":
                refs[member.get("role")].append(int(member.get("ref")))
        if group == "multipolygon":
            outer = list(polygonize([points(i) for i in refs["outer"]]))
            holes = list(polygonize([points(i) for i in refs["inner"]]))
            layers[role].append(shapely.union_all(outer).difference(shapely.union_all(holes)))
        elif group == "lanelet":
            ids = refs["left"][0], refs["right"][0]
            a, b = paired_bounds(*map(points, ids))
            if role == "crosswalk":
                if all(attrs[i].get("type") == "zebra_marking" for i in ids):
                    zebra.append((a, b))
            else:
                region = shapely.make_valid(Polygon(np.vstack([a, b[::-1]])))
                layers[role].extend(parts(region, "Polygon"))
    lines = []
    for key, info in attrs.items():
        kind, style = info.get("type"), info.get("subtype")
        if kind == "arrow":
            # The far approach at Bendplatz is labeled left and right in different maps.
            # Suppress conflicting directions only when the two symbols occupy the same space.
            center = LineString(points(key)).interpolate(0.5, normalized=True)
            if any(shape.covers(center) and turn != style for shape, turn in roadside(path, origin)[2]):
                continue
        if kind in {"line_thin", "line_thick", "stop_line", "curbstone", "road_border", "arrow"}:
            lines.append((points(key), kind, style))
    return {role: shapely.union_all(polys) for role, polys in layers.items()}, lines, zebra


@lru_cache(maxsize=16)
def roadside(path, origin):
    """Transform companion OpenDRIVE outlines from local (u,v) to the recording's metric frame."""
    (source,) = (path.parents[2] / "opendrive" / path.parent.name).glob("*.xodr")
    root = ElementTree.parse(source).getroot()
    offset = root.find("header/offset")
    if float(offset.get("hdg")) != 0:
        raise ValueError(f"Unexpected rotation in {source}")
    shift = np.array([float(offset.get(axis)) for axis in ("x", "y")]) - origin
    rails, gores, stencils = [], [], []
    for road in root.findall("road"):
        items = [
            el
            for el in road.findall("objects/object")
            if el.get("name") in RAIL | GORE or el.get("name", "").startswith(ARROW)
        ]
        if not items:
            continue
        stations = np.array([float(el.get("s")) for el in items])
        poses = reference_poses(road.findall("planView/geometry"), stations)
        for item, (x, y, heading) in zip(items, poses, strict=True):
            anchor = shift + (x, y) + float(item.get("t")) * np.array([-np.sin(heading), np.cos(heading)])
            angle = heading + float(item.get("hdg"))
            c, s = np.cos(angle), np.sin(angle)
            rotation = np.array([[c, s], [-s, c]])
            if item.get("name").startswith(ARROW):
                half = np.array([float(item.get(k)) for k in ("length", "width")]) / 2
                rectangle = half * np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]])
                turn = item.get("name").removeprefix(ARROW).removesuffix("_2")
                stencils.append((Polygon(anchor + rectangle @ rotation), turn))
                continue
            corners = item.findall("outline/cornerLocal")
            local = np.array([(float(el.get("u")), float(el.get("v"))) for el in corners])
            coords = anchor + local @ rotation
            if item.get("name") in RAIL:
                rails.append(LineString(coords))
            else:
                for region in parts(shapely.make_valid(Polygon(coords)), "Polygon"):
                    gores.append((region, np.array([c, s])))
    return rails, gores, stencils


def dashes(points, dash, gap):
    """Carry the phase across all samples of the same marked polyline."""
    position = 0
    period = dash + gap
    for a, b in pairwise(points):
        length = float(np.linalg.norm(b - a))
        if length <= 1e-9:
            continue
        for start in np.arange(-(position % period), length, period):
            begin, end = max(start, 0), min(start + dash, length)
            if end > begin:
                yield a + (b - a) * (begin / length), a + (b - a) * (end / length)
        position += length


def ground(size, scale, color):
    """A restrained, four-tone field fixed to the map, never regenerated between frames."""
    rng = np.random.default_rng(20260926)

    def wash(meters):
        grid = np.ceil(np.asarray(size)[::-1] / (meters * scale)).astype(int) + 1
        values = rng.integers(0, 256, tuple(grid), dtype=np.uint8)
        return Image.fromarray(values).resize(size, Image.Resampling.BICUBIC)

    coarse, fine = (6.2, 2.6) if color == VERGE else (3.7, 1.2)
    shade = Image.blend(wash(coarse), wash(fine), 0.32)
    base = np.array(ImageColor.getrgb(color))
    palette = np.array([base + delta for delta in (-8, -3, 2, 6)], dtype=np.uint8)
    tones = shade.point([int(x >= 75) + int(x >= 130) + int(x >= 172) for x in range(256)])
    tones.putpalette(palette.tobytes())
    return tones.convert("RGB")


class Atlas:
    """Render once in map coordinates. Every camera uses exact integer crops of this atlas."""

    def __init__(self, matrix, size, centers, ppm, land):
        self.scale = ppm * SCALE
        self.matrix = matrix
        top_left = centers * self.scale - np.array(size) * SCALE / 2
        self.origin = np.floor(top_left.min(0)) - 5
        self.offsets = np.rint(top_left - self.origin).astype(int)
        self.dim = self.offsets.max(0) + np.array(size) * SCALE + 5
        size = tuple(self.dim)
        self.image = ground(size, self.scale, land) if land == VERGE else Image.new("RGB", size, land)
        self.draw = ImageDraw.Draw(self.image)

    def project(self, points):
        return np.asarray(points) @ self.matrix * self.scale - self.origin

    def visible(self, p):
        return not ((p.max(0) < 0).any() or (p.min(0) >= self.dim).any())

    def stroke(self, p, color, meters):
        self.draw.line(
            list(map(tuple, p)), fill=color, width=max(1, round(meters * self.scale)), joint="curve"
        )

    def mask(self, region, offset=(0, 0)):
        # One mask per layer preserves both islands and holes in the road union.
        mask = Image.new("L", self.image.size)
        draw = ImageDraw.Draw(mask)
        for poly in sorted(parts(region, "Polygon"), key=lambda x: -x.area):
            outline = self.project(poly.exterior.coords) + offset
            if self.visible(outline):
                draw.polygon(list(map(tuple, outline)), fill=255)
                for hole in poly.interiors:
                    draw.polygon(list(map(tuple, self.project(hole.coords) + offset)), fill=0)
        return mask

    def paint(self, region, fill):
        self.image.paste(fill, mask=self.mask(region))

    def edge(self, region, color, width):
        for poly in parts(region, "Polygon"):
            for ring in [poly.exterior, *poly.interiors]:
                p = self.project(ring.coords)
                if self.visible(p):
                    self.stroke(p, color, width)

    def arrow(self, p, style):
        """Use the directed Lanelet2 way for the tail, length and orientation."""
        forward = p[-1] - p[0]
        right = np.array([-forward[1], forward[0]])

        def glyph(vertices):
            points = p[0] + np.asarray(vertices) @ [forward, right]
            self.draw.polygon(list(map(tuple, points)), fill=PAINT)

        if "straight" in style:
            glyph(
                [(0, -0.025), (0.68, -0.025), (0.63, -0.09), (1, 0), (0.63, 0.09), (0.68, 0.025), (0, 0.025)]
            )
        if style == "straight":
            return
        side = 1 if "right" in style else -1
        joint = 0.38 if "straight" in style else 0.62
        bend = [
            (0, -0.025),
            (joint, -0.025),
            (joint + 0.12, 0.082),
            (joint + 0.16, 0.025),
            (joint + 0.20, 0.27),
            (joint - 0.04, 0.174),
            (joint + 0.035, 0.143),
            (joint - 0.035, 0.025),
            (0, 0.025),
        ]
        glyph([(x, y * side) for x, y in bend])

    def markings(self, lines, zebra, domain):
        for path, kind, style in lines:
            p = self.project(path)
            if not self.visible(p) or kind in {"curbstone", "road_border"}:
                continue
            if kind == "arrow":
                self.arrow(p, style)
                continue
            thin = kind == "line_thin"
            if style == "dashed":
                dash, gap = (3.5, 5.5) if domain == "exiD" else (1.4, 2.0)
                if not thin:
                    dash, gap = 0.5, 0.3
                for segment in dashes(p, dash * self.scale, gap * self.scale):
                    self.stroke(segment, PAINT, 0.16 if thin else 0.4)
            elif style == "solid_dashed":
                normal = np.gradient(p, axis=0)[:, ::-1] * [-1, 1]
                normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
                self.stroke(p + normal * 0.14 * self.scale, PAINT, 0.12)
                for segment in dashes(p - normal * 0.14 * self.scale, 3.5 * self.scale, 5.5 * self.scale):
                    self.stroke(segment, PAINT, 0.12)
            else:
                self.stroke(p, PAINT, 0.14 if thin else 0.38)
        for a, b in zebra:
            left, right = LineString(a), LineString(b)
            count = round((left.length + right.length) / 2)
            for f in (np.arange(count) + 0.5) / count:
                pair = [edge.interpolate(f, normalized=True).coords[0] for edge in (left, right)]
                self.stroke(self.project(pair), PAINT, 0.5)

    def highway(self):
        # The normalized highD scenario has only three 4 m lanes, no registered aerial map.
        mid, scale = -self.origin[1], self.scale
        width = self.dim[0]
        y = np.abs((np.arange(self.dim[1]) - mid) / scale)
        stops = [0, 4.45, 5.44, 5.96, 6.0, 6.04, 6.13, 6.16, 6.48, 6.54, 6.63, 6.85, 7.25]
        tones = [
            ROAD,
            ROAD,
            "#A2B0BD",
            "#93A2AE",
            "#8795A2",
            "#8996A1",
            "#ABBBBF",
            "#C5CFCE",
            "#D6DDD8",
            "#EDEFE9",
            "#BDCEC1",
            "#CDDCCE",
            VERGE,
        ]
        rgb = np.array([ImageColor.getrgb(c) for c in tones])
        profile = np.column_stack([np.interp(y, stops, channel) for channel in rgb.T])
        band = Image.fromarray(profile.astype(np.uint8)[:, None, :]).resize(
            self.image.size, Image.Resampling.NEAREST
        )
        self.image.paste(
            band,
            mask=Image.fromarray(np.uint8(255 * np.clip((7.25 - y) / 0.65, 0, 1))[:, None]).resize(
                self.image.size
            ),
        )
        for sign in (-1, 1):
            for x in np.arange(-self.origin[0] % (2.4 * scale), width, 2.4 * scale):
                self.stroke([(x, mid + sign * a * scale) for a in (6.16, 6.54)], "#AAB7B7", 0.045)
            y = mid + sign * 5.88 * scale
            self.stroke([(0, y), (width, y)], PAINT, 0.16)
            y = mid + sign * 2 * scale
            for start in np.arange(-self.origin[0] % (9 * scale) - 9 * scale, width, 9 * scale):
                self.stroke([(start, y), (start + 3.6 * scale, y)], PAINT, 0.15)

    def paving(self, region):
        # Align fine joints to the long edge of the pedestrian area.
        tile = Image.new("RGB", self.image.size, PAVING)
        draw = ImageDraw.Draw(tile)
        axes = np.diff(self.project(region.minimum_rotated_rectangle.exterior.coords), axis=0)
        long = max(axes, key=np.linalg.norm)
        u = long / np.linalg.norm(long)
        v = np.array([-u[1], u[0]])
        center = self.dim / 2
        radius = np.linalg.norm(center)
        for normal, along, pitch in ((u, v, 1.35), (v, u, 0.89)):
            for d in np.arange(-radius, radius, self.scale * pitch):
                p = center + normal * d
                draw.line([tuple(p - radius * along), tuple(p + radius * along)], "#D2D3CE", width=2)
        self.paint(region, tile)

    def surroundings(self, layers, domain):
        for role, shade in [
            ("park", ISLAND),
            ("vegetation", ISLAND),
            ("play_street", SHOULDER),
            ("walkway", PAVING),
            ("parking", "#C7CFD0"),
            ("bus_lane", "#ABB7C2"),
            ("bicycle_lane", "#C9AC9F"),
            ("traffic_island", ISLAND if domain == "rounD" else PAVING),
            ("keepout", SHOULDER),
            ("emergency_lane", SHOULDER),
        ]:
            if role not in layers:
                continue
            area = layers[role]
            if role == "walkway":
                self.paving(area)
            elif shade == ISLAND:
                self.paint(area, ground(self.image.size, self.scale, shade))
            else:
                self.paint(area, shade)
            self.edge(area, "#B1BFB9", 0.075)
            if shade == ISLAND:
                self.edge(area, "#B4CCB5", 0.78)
                self.edge(area, "#D7DFCD", 0.47)
                self.edge(area, "#AFBCB2", 0.14)
                if role == "traffic_island":
                    # The large central island has a paved rim. Keep its true outer polygon.
                    center = max(parts(area, "Polygon"), key=lambda p: p.area)
                    self.edge(center.buffer(-0.52), "#D1D3C5", 0.81)
                    self.edge(center.buffer(-0.99), "#A7BCA7", 0.18)
        if "building" in layers:
            buildings = layers["building"]
            shadow = self.mask(buildings, np.array([0.54, 0.83]) * self.scale)
            self.image.paste("#BFC6C4", mask=shadow.filter(ImageFilter.GaussianBlur(0.20 * self.scale)))
            self.paint(buildings, "#F9F7F0")
            self.edge(buildings, "#B8B9B3", 0.12)
            self.paint(buildings.buffer(-0.36), "#D9DAD6")

    def infrastructure(self, path, origin, road, domain):
        rails, gores, _ = roadside(path, origin)
        for region, u in gores:
            if not self.visible(self.project(region.exterior.coords)):
                continue
            # Different map discretizations can overlap. Reserve all simulated lanes.
            region = region.difference(road)
            self.paint(region, "#B2BDCA")
            v = np.array([-u[1], u[0]])
            step = 3 if domain == "exiD" else 1.7
            for poly in parts(region, "Polygon"):
                uv = np.asarray(poly.exterior.coords) @ np.stack([u, v], axis=1)
                lo, hi = uv.min(0), uv.max(0)
                for at in np.arange(lo[0] - np.ptp(uv[:, 1]), hi[0], step):
                    line = LineString([at * u + lo[1] * v, (at + hi[1] - lo[1]) * u + hi[1] * v])
                    for segment in parts(line.intersection(poly), "LineString"):
                        self.stroke(self.project(segment.coords), PAINT, 0.27)
            self.edge(region, PAINT, 0.12)
        if not rails:
            return
        keep_clear = road.buffer(0.24)
        for line in rails:
            if not self.visible(self.project(line.coords)):
                continue
            for piece in parts(line.difference(keep_clear), "LineString"):
                if piece.length < 1:
                    continue
                p = self.project(piece.coords)
                self.stroke(p + np.array([0.10, 0.15]) * self.scale, "#B0BCB2", 0.28)
                self.stroke(p, "#819096", 0.24)
                self.stroke(p, "#E9EEEE", 0.11)

    def mapped(self, domain, metadata):
        path, origin = location(domain, metadata)
        layers, lines, zebra = features(path, origin)
        self.surroundings(layers, domain)
        road = road_graph(domain, metadata).drivable
        self.paint(road, ROAD)
        self.edge(road, "#9EAFBC", 0.59)
        self.edge(road, "#8697A6", 0.22)
        self.infrastructure(path, origin, road, domain)
        islands = layers["traffic_island"].buffer(-0.08) if domain == "rounD" else None
        for path, kind, _ in lines:
            if kind not in {"curbstone", "road_border"}:
                continue
            p = self.project(path)
            if self.visible(p):
                if islands is not None and islands.contains(
                    LineString(path).interpolate(0.5, normalized=True)
                ):
                    continue
                self.stroke(p, "#819298", 0.21)
                self.stroke(p, "#F6F5ED", 0.12)
        self.markings(lines, zebra, domain)
        if domain == "rounD":
            # Soften the survey cutoff so a clipped lane end cannot look like a kerb.
            hull = self.mask(road.convex_hull.buffer(-0.42))
            fade = hull.filter(ImageFilter.GaussianBlur(0.65 * self.scale)).point(lambda x: 255 - x)
            self.image.paste("#F6F8F6", mask=fade)


def surface(domain, metadata, matrix, size, centers, ppm):
    atlas = Atlas(matrix, size, centers, ppm, "#F0F0EB" if domain == "inD" else VERGE)
    if domain == "highD":
        atlas.highway()
    else:
        atlas.mapped(domain, metadata)
    return atlas.image, atlas.origin, atlas.offsets
