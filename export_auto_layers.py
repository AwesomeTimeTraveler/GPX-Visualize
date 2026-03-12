import json
import math
import argparse
from pathlib import Path

import numpy as np
from pyproj import Transformer
from shapely.geometry import Polygon, MultiPolygon, LineString, box
from shapely.ops import transform as shapely_transform
from skimage.measure import find_contours

import py3dep
import osmnx as ox


# ============================================================
# HELPERS
# ============================================================

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def load_processed_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def interpolate_at_mile(points, target_mi):
    if target_mi <= points[0]["cum_mi"]:
        return dict(points[0])
    if target_mi >= points[-1]["cum_mi"]:
        return dict(points[-1])

    for i in range(1, len(points)):
        m1 = points[i - 1]["cum_mi"]
        m2 = points[i]["cum_mi"]
        if m1 <= target_mi <= m2:
            if math.isclose(m1, m2):
                return dict(points[i])

            f = (target_mi - m1) / (m2 - m1)
            lat = points[i - 1]["lat"] + f * (points[i]["lat"] - points[i - 1]["lat"])
            lon = points[i - 1]["lon"] + f * (points[i]["lon"] - points[i - 1]["lon"])
            ele = None
            if points[i - 1].get("ele") is not None and points[i].get("ele") is not None:
                ele = points[i - 1]["ele"] + f * (points[i]["ele"] - points[i - 1]["ele"])

            return {
                "lat": lat,
                "lon": lon,
                "ele": ele,
                "cum_mi": target_mi
            }

    return dict(points[-1])


def extract_section(points, start_mi, end_mi):
    if start_mi > end_mi:
        start_mi, end_mi = end_mi, start_mi

    out = [interpolate_at_mile(points, start_mi)]
    for p in points:
        if start_mi < p["cum_mi"] < end_mi:
            out.append(dict(p))
    out.append(interpolate_at_mile(points, end_mi))
    return out


def simplify_line(coords, tolerance_m=20.0):
    if len(coords) < 2:
        return coords
    return list(LineString(coords).simplify(tolerance_m, preserve_topology=False).coords)


# ============================================================
# SVG HELPERS
# ============================================================

class CanvasProjector:
    def __init__(self, minx, miny, maxx, maxy, width_px=1800, margin_px=60):
        self.minx = minx
        self.miny = miny
        self.maxx = maxx
        self.maxy = maxy
        self.width_px = width_px
        self.margin_px = margin_px

        span_x = max(maxx - minx, 1.0)
        span_y = max(maxy - miny, 1.0)

        self.scale = (width_px - 2 * margin_px) / span_x
        self.height_px = int(span_y * self.scale + 2 * margin_px)

    def project(self, x, y):
        X = self.margin_px + (x - self.minx) * self.scale
        Y = self.margin_px + (self.maxy - y) * self.scale
        return X, Y


def svg_header(width_px, height_px):
    return (
        f'<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width_px}px" height="{height_px}px" '
        f'viewBox="0 0 {width_px} {height_px}">\n'
    )


def svg_footer():
    return "</svg>\n"


def line_to_svg_path(coords, projector):
    if not coords:
        return ""
    parts = []
    for i, (x, y) in enumerate(coords):
        X, Y = projector.project(x, y)
        parts.append(f"{'M' if i == 0 else 'L'} {X:.2f} {Y:.2f}")
    return " ".join(parts)


def polygon_to_svg_paths(poly, projector):
    paths = []

    ext = list(poly.exterior.coords)
    if ext:
        parts = []
        for i, (x, y) in enumerate(ext):
            X, Y = projector.project(x, y)
            parts.append(f"{'M' if i == 0 else 'L'} {X:.2f} {Y:.2f}")
        parts.append("Z")
        paths.append(" ".join(parts))

    for ring in poly.interiors:
        coords = list(ring.coords)
        parts = []
        for i, (x, y) in enumerate(coords):
            X, Y = projector.project(x, y)
            parts.append(f"{'M' if i == 0 else 'L'} {X:.2f} {Y:.2f}")
        parts.append("Z")
        paths.append(" ".join(parts))

    return paths


def write_svg(path: Path, width_px: int, height_px: int, groups: list[str]):
    txt = [svg_header(width_px, height_px)]
    txt.extend(groups)
    txt.append(svg_footer())
    path.write_text("".join(txt), encoding="utf-8")


# ============================================================
# ELEVATION PROFILE
# ============================================================

def build_elevation_profile_svg(points, start_mi, end_mi, width_px=1600, height_px=500, margin=60):
    prof = [(p["cum_mi"], p["ele"]) for p in points if p.get("ele") is not None]
    if not prof:
        return svg_header(width_px, height_px) + svg_footer()

    xs = [p[0] for p in prof]
    ys = [p[1] for p in prof]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    if math.isclose(min_x, max_x):
        max_x = min_x + 1
    if math.isclose(min_y, max_y):
        max_y = min_y + 1

    def proj(x, y):
        X = margin + (x - min_x) / (max_x - min_x) * (width_px - 2 * margin)
        Y = height_px - margin - (y - min_y) / (max_y - min_y) * (height_px - 2 * margin)
        return X, Y

    x0 = proj(start_mi, min_y)[0]
    x1 = proj(end_mi, min_y)[0]

    path_parts = []
    for i, (x, y) in enumerate(prof):
        X, Y = proj(x, y)
        path_parts.append(f"{'M' if i == 0 else 'L'} {X:.2f} {Y:.2f}")

    svg = [svg_header(width_px, height_px)]
    svg.append(f'  <rect x="0" y="0" width="{width_px}" height="{height_px}" fill="white"/>\n')
    svg.append(
        f'  <rect x="{min(x0, x1):.2f}" y="{margin}" width="{abs(x1-x0):.2f}" '
        f'height="{height_px - 2*margin}" fill="#d9efe3"/>\n'
    )
    svg.append(f'  <line x1="{margin}" y1="{height_px-margin}" x2="{width_px-margin}" y2="{height_px-margin}" stroke="#333" stroke-width="1"/>\n')
    svg.append(f'  <line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height_px-margin}" stroke="#333" stroke-width="1"/>\n')
    svg.append(f'  <line x1="{x0:.2f}" y1="{margin}" x2="{x0:.2f}" y2="{height_px-margin}" stroke="#127a5c" stroke-width="2" stroke-dasharray="6,4"/>\n')
    svg.append(f'  <line x1="{x1:.2f}" y1="{margin}" x2="{x1:.2f}" y2="{height_px-margin}" stroke="#127a5c" stroke-width="2" stroke-dasharray="6,4"/>\n')
    svg.append('  <g id="elevation_profile" fill="none" stroke="#202020" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">\n')
    svg.append(f'    <path d="{" ".join(path_parts)}" />\n')
    svg.append('  </g>\n')
    svg.append(svg_footer())
    return "".join(svg)


# ============================================================
# OSM + DEM FETCH
# ============================================================

def safe_features_from_bbox(bbox, tags, label):
    try:
        print(f"Fetching {label}...")
        return ox.features_from_bbox(bbox=bbox, tags=tags)
    except Exception as e:
        print(f"Warning: failed to fetch {label}: {e}")
        return None


def reproject_geoms(gdf, to_utm):
    if gdf is None or len(gdf) == 0:
        return []

    geoms = []
    for geom in gdf.geometry:
        if geom is None:
            continue
        geoms.append(shapely_transform(lambda x, y, z=None: to_utm.transform(x, y), geom))
    return geoms


def fetch_dem_and_contours(bbox_wgs84, dem_res_m=30, contour_interval_m=25):
    dem = py3dep.get_dem(bbox_wgs84, dem_res_m)

    z = np.asarray(dem.values, dtype=float)
    if "x" in dem.coords and "y" in dem.coords:
        xs = np.asarray(dem["x"].values, dtype=float)
        ys = np.asarray(dem["y"].values, dtype=float)
    else:
        raise RuntimeError("DEM output missing x/y coordinates")

    z = np.squeeze(z)
    if z.ndim != 2:
        raise RuntimeError(f"Expected 2D DEM, got shape {z.shape}")

    zmin = np.nanmin(z)
    zmax = np.nanmax(z)

    levels = np.arange(
        math.floor(zmin / contour_interval_m) * contour_interval_m,
        math.ceil(zmax / contour_interval_m) * contour_interval_m + contour_interval_m,
        contour_interval_m
    )

    contour_lines = []
    for lvl in levels:
        contours = find_contours(z, lvl)
        for arr in contours:
            coords = []
            for row, col in arr:
                col0 = int(np.clip(math.floor(col), 0, len(xs) - 2))
                row0 = int(np.clip(math.floor(row), 0, len(ys) - 2))
                fx = col - col0
                fy = row - row0
                x = xs[col0] + fx * (xs[col0 + 1] - xs[col0])
                y = ys[row0] + fy * (ys[row0 + 1] - ys[row0])
                coords.append((x, y))

            if len(coords) > 1:
                contour_lines.append((lvl, LineString(coords)))

    return contour_lines


# ============================================================
# LAYER BUILDERS
# ============================================================

def layer_group_polygons(group_id, polys, projector, fill, stroke="none"):
    parts = [f'  <g id="{group_id}" fill="{fill}" stroke="{stroke}" fill-rule="evenodd">\n']
    for poly in polys:
        for d in polygon_to_svg_paths(poly, projector):
            parts.append(f'    <path d="{d}" />\n')
    parts.append("  </g>\n")
    return "".join(parts)


def layer_group_lines(group_id, lines, projector, stroke, stroke_width, opacity=1.0):
    parts = [f'  <g id="{group_id}" fill="none" stroke="{stroke}" stroke-width="{stroke_width}" opacity="{opacity}" stroke-linecap="round" stroke-linejoin="round">\n']
    for coords in lines:
        d = line_to_svg_path(coords, projector)
        if d:
            parts.append(f'    <path d="{d}" />\n')
    parts.append("  </g>\n")
    return "".join(parts)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-json", required=True)
    parser.add_argument("--start-mile", type=float, default=0.0)
    parser.add_argument("--end-mile", type=float, default=24.0)
    parser.add_argument("--outdir", default="auto_exports")
    parser.add_argument("--buffer-deg", type=float, default=0.08)
    parser.add_argument("--dem-res-m", type=int, default=30)
    parser.add_argument("--contour-interval-m", type=int, default=25)
    parser.add_argument("--route-simplify-m", type=float, default=20.0)
    parser.add_argument("--feature-simplify-m", type=float, default=40.0)
    parser.add_argument("--width-px", type=int, default=1800)

    parser.add_argument("--with-protected", action="store_true")
    parser.add_argument("--with-water", action="store_true")
    parser.add_argument("--with-contours", action="store_true")
    parser.add_argument("--with-roads", action="store_true")
    parser.add_argument("--with-route", action="store_true")
    parser.add_argument("--with-selected-route", action="store_true")
    parser.add_argument("--with-state-lines", action="store_true")
    parser.add_argument("--with-county-lines", action="store_true")

    parser.add_argument("--with-all", action="store_true")
    args = parser.parse_args()

    if args.with_all:
        args.with_protected = True
        args.with_water = True
        args.with_contours = True
        args.with_roads = True
        args.with_route = True
        args.with_selected_route = True
        args.with_state_lines = True
        args.with_county_lines = True

    outdir = Path(args.outdir)
    ensure_dir(outdir)

    data = load_processed_json(args.processed_json)
    points = data["points"]
    section = extract_section(points, args.start_mile, args.end_mile)

    lats = [p["lat"] for p in points]
    lons = [p["lon"] for p in points]
    north = max(lats) + args.buffer_deg
    south = min(lats) - args.buffer_deg
    east = max(lons) + args.buffer_deg
    west = min(lons) - args.buffer_deg
    bbox = (north, south, east, west)
    bbox_wgs84 = (west, south, east, north)

    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32616", always_xy=True)

    full_route = [to_utm.transform(p["lon"], p["lat"]) for p in points]
    selected_route = [to_utm.transform(p["lon"], p["lat"]) for p in section]
    full_route = simplify_line(full_route, args.route_simplify_m)
    selected_route = simplify_line(selected_route, args.route_simplify_m)

    route_line = LineString(full_route)
    clip_box = box(*route_line.bounds).buffer(15000)

    # -------------------------
    # Fetch optional OSM layers
    # -------------------------
    protected_polys = []
    water_polys = []
    water_lines = []
    road_lines = []
    state_lines = []
    county_lines = []

    if args.with_protected:
        gdf = safe_features_from_bbox(
            bbox,
            {"boundary": "protected_area", "landuse": "forest", "natural": "wood"},
            "protected/forest"
        )
        for g in reproject_geoms(gdf, to_utm):
            gg = g.intersection(clip_box)
            if gg.is_empty:
                continue
            if isinstance(gg, Polygon):
                protected_polys.append(gg.simplify(args.feature_simplify_m, preserve_topology=True))
            elif isinstance(gg, MultiPolygon):
                for p in gg.geoms:
                    protected_polys.append(p.simplify(args.feature_simplify_m, preserve_topology=True))

    if args.with_water:
        gdf = safe_features_from_bbox(
            bbox,
            {"natural": "water", "waterway": True},
            "water"
        )
        for g in reproject_geoms(gdf, to_utm):
            gg = g.intersection(clip_box)
            if gg.is_empty:
                continue
            if gg.geom_type in ("Polygon", "MultiPolygon"):
                try:
                    parts = gg.geoms
                except Exception:
                    parts = [gg]
                for p in parts:
                    water_polys.append(p.simplify(args.feature_simplify_m, preserve_topology=True))
            elif gg.geom_type in ("LineString", "MultiLineString"):
                try:
                    parts = gg.geoms
                except Exception:
                    parts = [gg]
                for p in parts:
                    water_lines.append(list(p.simplify(args.feature_simplify_m, preserve_topology=False).coords))

    if args.with_roads:
        gdf = safe_features_from_bbox(
            bbox,
            {"highway": [
                "motorway", "trunk", "primary", "secondary", "tertiary",
                "unclassified", "residential", "service", "track"
            ]},
            "roads"
        )
        for g in reproject_geoms(gdf, to_utm):
            gg = g.intersection(clip_box)
            if gg.is_empty:
                continue
            if gg.geom_type in ("LineString", "MultiLineString"):
                try:
                    parts = gg.geoms
                except Exception:
                    parts = [gg]
                for p in parts:
                    road_lines.append(list(p.simplify(args.feature_simplify_m, preserve_topology=False).coords))

    if args.with_state_lines:
        gdf = safe_features_from_bbox(
            bbox,
            {"boundary": "administrative", "admin_level": "4"},
            "state lines"
        )
        for g in reproject_geoms(gdf, to_utm):
            gg = g.intersection(clip_box)
            if gg.is_empty:
                continue
            if gg.geom_type in ("LineString", "MultiLineString"):
                try:
                    parts = gg.geoms
                except Exception:
                    parts = [gg]
                for p in parts:
                    state_lines.append(list(p.simplify(args.feature_simplify_m, preserve_topology=False).coords))
            elif gg.geom_type in ("Polygon", "MultiPolygon"):
                # use boundaries
                b = gg.boundary
                try:
                    parts = b.geoms
                except Exception:
                    parts = [b]
                for p in parts:
                    if p.geom_type == "LineString":
                        state_lines.append(list(p.simplify(args.feature_simplify_m, preserve_topology=False).coords))

    if args.with_county_lines:
        gdf = safe_features_from_bbox(
            bbox,
            {"boundary": "administrative", "admin_level": "6"},
            "county lines"
        )
        for g in reproject_geoms(gdf, to_utm):
            gg = g.intersection(clip_box)
            if gg.is_empty:
                continue
            if gg.geom_type in ("LineString", "MultiLineString"):
                try:
                    parts = gg.geoms
                except Exception:
                    parts = [gg]
                for p in parts:
                    county_lines.append(list(p.simplify(args.feature_simplify_m, preserve_topology=False).coords))
            elif gg.geom_type in ("Polygon", "MultiPolygon"):
                b = gg.boundary
                try:
                    parts = b.geoms
                except Exception:
                    parts = [b]
                for p in parts:
                    if p.geom_type == "LineString":
                        county_lines.append(list(p.simplify(args.feature_simplify_m, preserve_topology=False).coords))

    contour_paths = []
    if args.with_contours:
        try:
            for lvl, line in fetch_dem_and_contours(
                bbox_wgs84=bbox_wgs84,
                dem_res_m=args.dem_res_m,
                contour_interval_m=args.contour_interval_m
            ):
                clipped = line.intersection(clip_box)
                if clipped.is_empty:
                    continue
                if clipped.geom_type == "LineString":
                    contour_paths.append(list(clipped.simplify(args.feature_simplify_m, preserve_topology=False).coords))
                elif clipped.geom_type == "MultiLineString":
                    for part in clipped.geoms:
                        contour_paths.append(list(part.simplify(args.feature_simplify_m, preserve_topology=False).coords))
        except Exception as e:
            print(f"Warning: contour generation failed: {e}")

    # -------------------------
    # Canvas bounds
    # -------------------------
    minx, miny, maxx, maxy = route_line.bounds

    def expand_bounds_from_lines(lines):
        nonlocal minx, miny, maxx, maxy
        for coords in lines:
            if not coords:
                continue
            xs = [c[0] for c in coords]
            ys = [c[1] for c in coords]
            minx = min(minx, min(xs)); miny = min(miny, min(ys))
            maxx = max(maxx, max(xs)); maxy = max(maxy, max(ys))

    def expand_bounds_from_polys(polys):
        nonlocal minx, miny, maxx, maxy
        for poly in polys:
            bx = poly.bounds
            minx = min(minx, bx[0]); miny = min(miny, bx[1])
            maxx = max(maxx, bx[2]); maxy = max(maxy, bx[3])

    expand_bounds_from_polys(protected_polys)
    expand_bounds_from_polys(water_polys)
    expand_bounds_from_lines(water_lines)
    expand_bounds_from_lines(road_lines)
    expand_bounds_from_lines(state_lines)
    expand_bounds_from_lines(county_lines)
    expand_bounds_from_lines(contour_paths)

    projector = CanvasProjector(minx, miny, maxx, maxy, width_px=args.width_px, margin_px=60)

    groups = []

    if args.with_protected and protected_polys:
        g = layer_group_polygons("protected_land", protected_polys, projector, fill="#dcefd8")
        groups.append(g)
        write_svg(outdir / "protected_land.svg", projector.width_px, projector.height_px, [g])

    if args.with_water:
        if water_polys:
            g = layer_group_polygons("water_polygons", water_polys, projector, fill="#d8eef7")
            groups.append(g)
            write_svg(outdir / "water_polygons.svg", projector.width_px, projector.height_px, [g])
        if water_lines:
            g = layer_group_lines("water_lines", water_lines, projector, stroke="#8cc5da", stroke_width=1.5)
            groups.append(g)
            write_svg(outdir / "water_lines.svg", projector.width_px, projector.height_px, [g])

    if args.with_contours and contour_paths:
        g = layer_group_lines("contours", contour_paths, projector, stroke="#b8b0a4", stroke_width=1, opacity=1.0)
        groups.append(g)
        write_svg(outdir / "contours.svg", projector.width_px, projector.height_px, [g])

    if args.with_roads and road_lines:
        g = layer_group_lines("roads", road_lines, projector, stroke="#d3c7b8", stroke_width=1.2, opacity=1.0)
        groups.append(g)
        write_svg(outdir / "roads.svg", projector.width_px, projector.height_px, [g])

    if args.with_state_lines and state_lines:
        g = layer_group_lines("state_lines", state_lines, projector, stroke="#7f7f7f", stroke_width=2.2, opacity=1.0)
        groups.append(g)
        write_svg(outdir / "state_lines.svg", projector.width_px, projector.height_px, [g])

    if args.with_county_lines and county_lines:
        g = layer_group_lines("county_lines", county_lines, projector, stroke="#a5a5a5", stroke_width=0.8, opacity=0.8)
        groups.append(g)
        write_svg(outdir / "county_lines.svg", projector.width_px, projector.height_px, [g])

    if args.with_route:
        g = layer_group_lines("full_route", [full_route], projector, stroke="#9a9a9a", stroke_width=4, opacity=1.0)
        groups.append(g)
        write_svg(outdir / "route_full.svg", projector.width_px, projector.height_px, [g])

    if args.with_selected_route:
        g = layer_group_lines("selected_route", [selected_route], projector, stroke="#127a5c", stroke_width=7, opacity=1.0)
        groups.append(g)
        write_svg(outdir / "route_selected.svg", projector.width_px, projector.height_px, [g])

    # combined map
    if groups:
        write_svg(outdir / "all_layers_map.svg", projector.width_px, projector.height_px, groups)

    # always export elevation profile
    profile_svg = build_elevation_profile_svg(points, args.start_mile, args.end_mile)
    (outdir / "elevation_profile.svg").write_text(profile_svg, encoding="utf-8")

    print(f"Wrote outputs to: {outdir.resolve()}")
    print("Available files depend on the enabled layers.")


if __name__ == "__main__":
    main()