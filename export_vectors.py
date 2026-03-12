import json
import math
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Any

from pyproj import Transformer
from shapely.geometry import shape, Polygon, MultiPolygon, LineString, box
from shapely.ops import transform as shapely_transform
from shapely.geometry.base import BaseGeometry


# ============================================================
# HELPERS
# ============================================================
import osmnx as ox

def download_forest_polygons(bbox):
    """
    Download forest / protected land polygons from OpenStreetMap
    inside a bounding box.
    """
    north, south, east, west = bbox

    tags = {
        "boundary": "protected_area"
    }

    gdf = ox.geometries_from_bbox(north, south, east, west, tags)

    if gdf.empty:
        return []

    return [geom for geom in gdf.geometry if geom is not None]


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def load_processed_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def interpolate_at_mile(points: List[Dict[str, Any]], target_mi: float) -> Dict[str, Any]:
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


def extract_section(points: List[Dict[str, Any]], start_mi: float, end_mi: float) -> List[Dict[str, Any]]:
    if start_mi > end_mi:
        start_mi, end_mi = end_mi, start_mi

    out = [interpolate_at_mile(points, start_mi)]
    for p in points:
        if start_mi < p["cum_mi"] < end_mi:
            out.append(dict(p))
    out.append(interpolate_at_mile(points, end_mi))
    return out


def simplify_points_utm(points_utm: List[Tuple[float, float]], tolerance_m: float) -> List[Tuple[float, float]]:
    if len(points_utm) < 2:
        return points_utm
    line = LineString(points_utm)
    simp = line.simplify(tolerance_m, preserve_topology=False)
    return list(simp.coords)


# ============================================================
# PROJECTION / CANVAS
# ============================================================

class CanvasProjector:
    def __init__(self, minx, miny, maxx, maxy, width_px=1600, margin_px=60):
        self.minx = minx
        self.miny = miny
        self.maxx = maxx
        self.maxy = maxy
        self.width_px = width_px
        self.margin_px = margin_px

        span_x = maxx - minx
        span_y = maxy - miny

        if span_x <= 0:
            span_x = 1.0
        if span_y <= 0:
            span_y = 1.0

        self.scale = (width_px - 2 * margin_px) / span_x
        self.height_px = int((span_y * self.scale) + 2 * margin_px)

    def project_xy(self, x, y):
        X = self.margin_px + (x - self.minx) * self.scale
        Y = self.margin_px + (self.maxy - y) * self.scale
        return X, Y


def line_coords_to_svg_path(coords: List[Tuple[float, float]], projector: CanvasProjector) -> str:
    if not coords:
        return ""
    parts = []
    for i, (x, y) in enumerate(coords):
        X, Y = projector.project_xy(x, y)
        parts.append(f"{'M' if i == 0 else 'L'} {X:.2f} {Y:.2f}")
    return " ".join(parts)


def polygon_to_svg_paths(poly: Polygon, projector: CanvasProjector) -> List[str]:
    paths = []

    exterior = list(poly.exterior.coords)
    if exterior:
        parts = []
        for i, (x, y) in enumerate(exterior):
            X, Y = projector.project_xy(x, y)
            parts.append(f"{'M' if i == 0 else 'L'} {X:.2f} {Y:.2f}")
        parts.append("Z")
        paths.append(" ".join(parts))

    for interior in poly.interiors:
        coords = list(interior.coords)
        if coords:
            parts = []
            for i, (x, y) in enumerate(coords):
                X, Y = projector.project_xy(x, y)
                parts.append(f"{'M' if i == 0 else 'L'} {X:.2f} {Y:.2f}")
            parts.append("Z")
            paths.append(" ".join(parts))

    return paths


# ============================================================
# FOREST INPUT
# ============================================================

def load_forest_geometries(path: str) -> List[BaseGeometry]:
    ext = Path(path).suffix.lower()

    if ext in [".geojson", ".json"]:
        with open(path, "r", encoding="utf-8") as f:
            gj = json.load(f)

        feats = gj.get("features", [])
        geoms = []
        for feat in feats:
            geom = feat.get("geometry")
            if geom:
                geoms.append(shape(geom))
        return geoms

    try:
        import geopandas as gpd
    except ImportError:
        raise RuntimeError(
            "Non-GeoJSON forest input requires geopandas. Install with: pip install geopandas"
        )

    gdf = gpd.read_file(path)
    return [g for g in gdf.geometry if g is not None]


# ============================================================
# SVG BUILDERS
# ============================================================

def svg_header(width_px: int, height_px: int) -> str:
    return (
        f'<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width_px}px" height="{height_px}px" '
        f'viewBox="0 0 {width_px} {height_px}">\n'
    )


def svg_footer() -> str:
    return "</svg>\n"


def build_route_svg_group(projector: CanvasProjector, route_coords, stroke="#666666", stroke_width=4, group_id="route"):
    d = line_coords_to_svg_path(route_coords, projector)
    return (
        f'  <g id="{group_id}" fill="none" stroke="{stroke}" stroke-width="{stroke_width}" '
        f'stroke-linecap="round" stroke-linejoin="round">\n'
        f'    <path d="{d}" />\n'
        f'  </g>\n'
    )


def build_forest_svg_group(projector: CanvasProjector, forest_polys: List[Polygon],
                           fill="#dcefd8", stroke="none", group_id="forest_background") -> str:
    parts = [f'  <g id="{group_id}" fill="{fill}" stroke="{stroke}" fill-rule="evenodd">\n']
    for poly in forest_polys:
        for d in polygon_to_svg_paths(poly, projector):
            parts.append(f'    <path d="{d}" />\n')
    parts.append("  </g>\n")
    return "".join(parts)


def build_elevation_profile_svg(points: List[Dict[str, Any]], start_mi: float, end_mi: float,
                                width_px=1600, height_px=500, margin=60) -> str:
    xs = [p["cum_mi"] for p in points if p.get("ele") is not None]
    ys = [p["ele"] for p in points if p.get("ele") is not None]

    if not xs or not ys:
        return svg_header(width_px, height_px) + svg_footer()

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

    path_parts = []
    started = False
    for p in points:
        if p.get("ele") is None:
            continue
        X, Y = proj(p["cum_mi"], p["ele"])
        path_parts.append(f"{'M' if not started else 'L'} {X:.2f} {Y:.2f}")
        started = True

    x0 = proj(start_mi, min_y)[0]
    x1 = proj(end_mi, min_y)[0]

    svg = [svg_header(width_px, height_px)]
    svg.append(f'  <rect x="0" y="0" width="{width_px}" height="{height_px}" fill="white"/>\n')
    svg.append(
        f'  <rect x="{min(x0, x1):.2f}" y="{margin}" width="{abs(x1 - x0):.2f}" '
        f'height="{height_px - 2*margin}" fill="#cdebdc"/>\n'
    )
    svg.append(f'  <line x1="{margin}" y1="{height_px-margin}" x2="{width_px-margin}" y2="{height_px-margin}" stroke="#444" stroke-width="1"/>\n')
    svg.append(f'  <line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height_px-margin}" stroke="#444" stroke-width="1"/>\n')
    svg.append(f'  <line x1="{x0:.2f}" y1="{margin}" x2="{x0:.2f}" y2="{height_px-margin}" stroke="#2b8c66" stroke-width="2" stroke-dasharray="6,4"/>\n')
    svg.append(f'  <line x1="{x1:.2f}" y1="{margin}" x2="{x1:.2f}" y2="{height_px-margin}" stroke="#2b8c66" stroke-width="2" stroke-dasharray="6,4"/>\n')
    svg.append(
        '  <g id="elevation_profile" fill="none" stroke="#222222" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">\n'
    )
    svg.append(f'    <path d="{" ".join(path_parts)}"/>\n')
    svg.append('  </g>\n')
    svg.append(svg_footer())
    return "".join(svg)


# ============================================================
# PUBLIC EXPORT FUNCTION FOR STREAMLIT + CLI
# ============================================================

def generate_vector_exports(
    processed_json_path: str,
    forest_path: str,
    start_mile: float,
    end_mile: float,
    outdir: str = "vector_exports",
    route_simplify_m: float = 20.0,
    forest_simplify_m: float = 80.0,
    buffer_m: float = 15000.0,
    width_px: int = 1800
):
    outdir_path = Path(outdir)
    ensure_dir(outdir_path)

    data = load_processed_json(processed_json_path)
    points = data["points"]
    selected_points = extract_section(points, start_mile, end_mile)

    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32616", always_xy=True)
    to_wgs = Transformer.from_crs("EPSG:32616", "EPSG:4326", always_xy=True)

    full_coords_utm = [to_utm.transform(p["lon"], p["lat"]) for p in points]
    selected_coords_utm = [to_utm.transform(p["lon"], p["lat"]) for p in selected_points]

    full_coords_utm = simplify_points_utm(full_coords_utm, route_simplify_m)
    selected_coords_utm = simplify_points_utm(selected_coords_utm, route_simplify_m)

    full_line = LineString(full_coords_utm)
    route_bbox = full_line.bounds
    clip_box = box(
        route_bbox[0] - buffer_m,
        route_bbox[1] - buffer_m,
        route_bbox[2] + buffer_m,
        route_bbox[3] + buffer_m
    )

    #forest_geoms = load_forest_geometries(forest_path)

    if forest_path == "auto":
        print("Downloading forest polygons from OpenStreetMap...")
        north = max(p["lat"] for p in points)
        south = min(p["lat"] for p in points)
        east = max(p["lon"] for p in points)
        west = min(p["lon"] for p in points)

        forest_geoms = download_forest_polygons((north, south, east, west))
    else:
        forest_geoms = load_forest_geometries(forest_path)

    projected_forest = []
    for geom in forest_geoms:
        bounds = geom.bounds
        looks_lonlat = (
            -180 <= bounds[0] <= 180 and -180 <= bounds[2] <= 180 and
            -90 <= bounds[1] <= 90 and -90 <= bounds[3] <= 90
        )

        if looks_lonlat:
            geom_utm = shapely_transform(lambda x, y, z=None: to_utm.transform(x, y), geom)
        else:
            geom_utm = geom

        clipped = geom_utm.intersection(clip_box)
        if clipped.is_empty:
            continue

        if isinstance(clipped, Polygon):
            projected_forest.append(clipped.simplify(forest_simplify_m, preserve_topology=True))
        elif isinstance(clipped, MultiPolygon):
            for poly in clipped.geoms:
                projected_forest.append(poly.simplify(forest_simplify_m, preserve_topology=True))

    minx, miny, maxx, maxy = full_line.bounds
    for poly in projected_forest:
        bx = poly.bounds
        minx = min(minx, bx[0])
        miny = min(miny, bx[1])
        maxx = max(maxx, bx[2])
        maxy = max(maxy, bx[3])

    projector = CanvasProjector(minx, miny, maxx, maxy, width_px=width_px, margin_px=60)

    forest_group = build_forest_svg_group(projector, projected_forest)
    full_route_group = build_route_svg_group(projector, full_coords_utm, stroke="#a0a0a0", stroke_width=4, group_id="full_route")
    selected_route_group = build_route_svg_group(projector, selected_coords_utm, stroke="#127a5c", stroke_width=7, group_id="selected_route")

    forest_svg = svg_header(projector.width_px, projector.height_px) + forest_group + svg_footer()
    route_full_svg = svg_header(projector.width_px, projector.height_px) + full_route_group + svg_footer()
    route_selected_svg = svg_header(projector.width_px, projector.height_px) + selected_route_group + svg_footer()

    composite_svg = (
        svg_header(projector.width_px, projector.height_px)
        + forest_group
        + full_route_group
        + selected_route_group
        + svg_footer()
    )

    profile_svg = build_elevation_profile_svg(points, start_mile, end_mile, width_px=1600, height_px=500, margin=60)

    # Write files
    (outdir_path / "forest_overlay.svg").write_text(forest_svg, encoding="utf-8")
    (outdir_path / "route_full.svg").write_text(route_full_svg, encoding="utf-8")
    (outdir_path / "route_selected.svg").write_text(route_selected_svg, encoding="utf-8")
    (outdir_path / "composite_map.svg").write_text(composite_svg, encoding="utf-8")
    (outdir_path / "elevation_profile.svg").write_text(profile_svg, encoding="utf-8")

    # Optional combined Illustrator-friendly file with both map and profile stacked vertically
    combined_width = max(projector.width_px, 1600)
    combined_height = projector.height_px + 80 + 500

    combined_svg = [
        svg_header(combined_width, combined_height),
        f'  <g id="map_panel" transform="translate(0,0)">\n',
        forest_group,
        full_route_group,
        selected_route_group,
        '  </g>\n'
    ]

    # embed profile as vector group shifted downward
    # strip outer svg wrapper
    profile_inner = profile_svg.split("\n", 1)[1].rsplit("</svg>", 1)[0]
    combined_svg.append(f'  <g id="profile_panel" transform="translate(0,{projector.height_px + 40})">\n')
    combined_svg.append(profile_inner)
    combined_svg.append('  </g>\n')
    combined_svg.append(svg_footer())

    combined_text = "".join(combined_svg)
    (outdir_path / "all_layers.svg").write_text(combined_text, encoding="utf-8")

    full_coords_lonlat = [to_wgs.transform(x, y) for x, y in full_coords_utm]
    selected_coords_lonlat = [to_wgs.transform(x, y) for x, y in selected_coords_utm]

    route_full_geojson = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {"name": "full_route"},
            "geometry": {"type": "LineString", "coordinates": [[lon, lat] for lon, lat in full_coords_lonlat]}
        }]
    }
    route_selected_geojson = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {"name": "selected_route"},
            "geometry": {"type": "LineString", "coordinates": [[lon, lat] for lon, lat in selected_coords_lonlat]}
        }]
    }

    (outdir_path / "route_full.geojson").write_text(json.dumps(route_full_geojson), encoding="utf-8")
    (outdir_path / "route_selected.geojson").write_text(json.dumps(route_selected_geojson), encoding="utf-8")

    return {
        "forest_overlay.svg": forest_svg,
        "route_full.svg": route_full_svg,
        "route_selected.svg": route_selected_svg,
        "composite_map.svg": composite_svg,
        "elevation_profile.svg": profile_svg,
        "all_layers.svg": combined_text,
        "route_full.geojson": json.dumps(route_full_geojson),
        "route_selected.geojson": json.dumps(route_selected_geojson),
    }


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-json", required=True)
    parser.add_argument("--forest", required=True)
    parser.add_argument("--outdir", default="vector_exports")
    parser.add_argument("--start-mile", type=float, default=0.0)
    parser.add_argument("--end-mile", type=float, default=24.0)
    parser.add_argument("--route-simplify-m", type=float, default=20.0)
    parser.add_argument("--forest-simplify-m", type=float, default=80.0)
    parser.add_argument("--buffer-m", type=float, default=15000.0)
    parser.add_argument("--width-px", type=int, default=1800)
    args = parser.parse_args()

    generate_vector_exports(
        processed_json_path=args.processed_json,
        forest_path=args.forest,
        start_mile=args.start_mile,
        end_mile=args.end_mile,
        outdir=args.outdir,
        route_simplify_m=args.route_simplify_m,
        forest_simplify_m=args.forest_simplify_m,
        buffer_m=args.buffer_m,
        width_px=args.width_px,
    )

    print(f"Wrote vector exports to: {Path(args.outdir).resolve()}")


if __name__ == "__main__":
    main()