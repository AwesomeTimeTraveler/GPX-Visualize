# process_gpx_once.py

import io
import json
import math
import time
import base64
import hashlib
import argparse
from pathlib import Path

import gpxpy
import requests

API_URL = "https://api.opentopodata.org/v1/ned10m"

SEGMENTS = [
    ("S01_NT_to_Morehead",                  0.0,   25.0),
    ("S02_Morehead_to_CaveRun",            25.0,   43.0),
    ("S03_CaveRun_to_Frenchburg",          43.0,   67.0),
    ("S04_Frenchburg_to_NaturalBridge",    67.0,   93.0),
    ("S05_NaturalBridge_to_Heidelberg",    93.0,  126.0),
    ("S06_Heidelberg_to_TurkeyFoot",      126.0,  154.0),
    ("S07_TurkeyFoot_to_McKee",           154.0,  177.0),
    ("S08_McKee_to_London",               177.0,  207.0),
    ("S09_London_to_CumberlandFalls",     207.0,  244.0),
    ("S10_CumberlandFalls_to_Yamacraw",   244.0,  270.0),
    ("S11_Yamacraw_to_SouthernTerminus",  270.0,  341.0),
]


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def load_gpx(path):
    with open(path, "r", encoding="utf-8") as f:
        gpx = gpxpy.parse(f)

    pts = []
    for trk in gpx.tracks:
        for seg in trk.segments:
            for p in seg.points:
                pts.append({
                    "lat": p.latitude,
                    "lon": p.longitude,
                    "ele": p.elevation
                })

    if len(pts) < 2:
        raise ValueError("GPX does not contain enough track points.")

    # force north -> south
    if pts[-1]["lat"] > pts[0]["lat"]:
        pts.reverse()

    return pts


def densify(points, spacing_m=120.0):
    out = [dict(points[0])]
    out[0]["cum_m"] = 0.0
    out[0]["cum_mi"] = 0.0
    cumulative_m = 0.0

    for i in range(1, len(points)):
        p1 = points[i - 1]
        p2 = points[i]
        d = haversine_m(p1["lat"], p1["lon"], p2["lat"], p2["lon"])
        if d <= 0:
            continue

        steps = max(1, int(math.ceil(d / spacing_m)))
        prev_lat = out[-1]["lat"]
        prev_lon = out[-1]["lon"]

        for s in range(1, steps + 1):
            f = s / steps
            lat = p1["lat"] + f * (p2["lat"] - p1["lat"])
            lon = p1["lon"] + f * (p2["lon"] - p1["lon"])

            ele = None
            if p1.get("ele") is not None and p2.get("ele") is not None:
                ele = p1["ele"] + f * (p2["ele"] - p1["ele"])

            step_d = haversine_m(prev_lat, prev_lon, lat, lon)
            cumulative_m += step_d

            out.append({
                "lat": lat,
                "lon": lon,
                "ele": ele,
                "cum_m": cumulative_m,
                "cum_mi": cumulative_m / 1609.344
            })

            prev_lat = lat
            prev_lon = lon

    return out


def has_good_elevation(points):
    vals = [p.get("ele") for p in points]
    non_null = sum(v is not None for v in vals)
    return non_null >= int(0.95 * len(points))

def count_missing_elevation(points):
    return sum(p.get("ele") is None for p in points)


def sample_missing_elevation_api(points, chunk_size=100, pause_s=1.2, max_retries=6):
    """
    Only query OpenTopoData for points where ele is None.
    This is much lighter than resampling the entire route.
    """
    missing_idx = [i for i, p in enumerate(points) if p.get("ele") is None]

    if not missing_idx:
        return

    for start in range(0, len(missing_idx), chunk_size):
        idx_chunk = missing_idx[start:start + chunk_size]
        pt_chunk = [points[i] for i in idx_chunk]
        locations = "|".join(f"{p['lat']},{p['lon']}" for p in pt_chunk)

        success = False
        for attempt in range(max_retries):
            r = requests.get(API_URL, params={"locations": locations}, timeout=60)

            if r.status_code == 429:
                sleep_s = pause_s * (2 ** attempt)
                print(f"429 on missing-elevation chunk, sleeping {sleep_s:.1f}s...")
                time.sleep(sleep_s)
                continue

            r.raise_for_status()
            data = r.json()

            if "results" not in data:
                raise RuntimeError(f"Unexpected API response: {data}")

            results = data["results"]
            if len(results) != len(idx_chunk):
                raise RuntimeError("Elevation API returned wrong number of rows.")

            for idx, row in zip(idx_chunk, results):
                points[idx]["ele"] = row.get("elevation")

            success = True
            break

        if not success:
            raise RuntimeError("Failed to fill missing elevation values after retries.")

        if start + chunk_size < len(missing_idx):
            time.sleep(pause_s)


def interpolate_remaining_null_elevations(points):
    """
    Final cleanup: linearly interpolate any remaining null runs
    between valid neighbors. Edge nulls inherit nearest valid value.
    """
    n = len(points)
    valid = [i for i, p in enumerate(points) if p.get("ele") is not None]

    if not valid:
        raise RuntimeError("No elevation values available at all after repair.")

    # fill leading nulls
    first_valid = valid[0]
    for i in range(0, first_valid):
        points[i]["ele"] = points[first_valid]["ele"]

    # fill trailing nulls
    last_valid = valid[-1]
    for i in range(last_valid + 1, n):
        points[i]["ele"] = points[last_valid]["ele"]

    # fill interior null runs
    i = 0
    while i < n:
        if points[i].get("ele") is not None:
            i += 1
            continue

        start_null = i
        while i < n and points[i].get("ele") is None:
            i += 1
        end_null = i - 1

        left = start_null - 1
        right = i

        if left >= 0 and right < n and points[left].get("ele") is not None and points[right].get("ele") is not None:
            z1 = points[left]["ele"]
            z2 = points[right]["ele"]
            m1 = points[left]["cum_mi"]
            m2 = points[right]["cum_mi"]

            if math.isclose(m1, m2):
                for j in range(start_null, end_null + 1):
                    points[j]["ele"] = z1
            else:
                for j in range(start_null, end_null + 1):
                    mj = points[j]["cum_mi"]
                    f = (mj - m1) / (m2 - m1)
                    points[j]["ele"] = z1 + f * (z2 - z1)

def sample_elevation_api(points, chunk_size=100, pause_s=1.2, max_retries=6):
    elevations = []

    for i in range(0, len(points), chunk_size):
        chunk = points[i:i + chunk_size]
        locations = "|".join(f"{p['lat']},{p['lon']}" for p in chunk)

        success = False
        for attempt in range(max_retries):
            r = requests.get(API_URL, params={"locations": locations}, timeout=60)

            if r.status_code == 429:
                sleep_s = pause_s * (2 ** attempt)
                print(f"429 at chunk {i//chunk_size + 1}, sleeping {sleep_s:.1f}s...")
                time.sleep(sleep_s)
                continue

            r.raise_for_status()
            data = r.json()
            if "results" not in data:
                raise RuntimeError(f"Unexpected API response: {data}")

            for row in data["results"]:
                elevations.append(row.get("elevation"))

            success = True
            break

        if not success:
            raise RuntimeError(f"Failed after retries on chunk starting at point {i}")

        if i + chunk_size < len(points):
            time.sleep(pause_s)

    if len(elevations) != len(points):
        raise RuntimeError("Elevation result length mismatch.")

    for p, z in zip(points, elevations):
        p["ele"] = z


def smooth_elevation(points, window=5):
    if window <= 1:
        return

    vals = [p["ele"] for p in points]
    out = []
    half = window // 2

    for i in range(len(vals)):
        lo = max(0, i - half)
        hi = min(len(vals), i + half + 1)
        chunk = [v for v in vals[lo:hi] if v is not None]
        out.append(sum(chunk) / len(chunk) if chunk else None)

    for p, z in zip(points, out):
        p["ele"] = z


def ascent_descent(points, deadband_m=3.0):
    gain = 0.0
    loss = 0.0
    for i in range(1, len(points)):
        z1 = points[i - 1]["ele"]
        z2 = points[i]["ele"]
        if z1 is None or z2 is None:
            continue
        dz = z2 - z1
        if dz >= deadband_m:
            gain += dz
        elif dz <= -deadband_m:
            loss += -dz
    return gain, loss


def interpolate_at_mile(points, target_mi):
    if target_mi <= points[0]["cum_mi"]:
        q = dict(points[0])
        q["cum_mi"] = target_mi
        return q
    if target_mi >= points[-1]["cum_mi"]:
        q = dict(points[-1])
        q["cum_mi"] = target_mi
        return q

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
            if points[i - 1]["ele"] is not None and points[i]["ele"] is not None:
                ele = points[i - 1]["ele"] + f * (points[i]["ele"] - points[i - 1]["ele"])

            return {
                "lat": lat,
                "lon": lon,
                "ele": ele,
                "cum_m": target_mi * 1609.344,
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


def section_stats(points, start_mi, end_mi, deadband_m=3.0):
    sec = extract_section(points, start_mi, end_mi)
    gain_m, loss_m = ascent_descent(sec, deadband_m=deadband_m)
    return {
        "start_mile": round(start_mi, 2),
        "end_mile": round(end_mi, 2),
        "distance_mi": round(abs(end_mi - start_mi), 2),
        "gain_m": round(gain_m, 1),
        "loss_m": round(loss_m, 1),
        "gain_ft": round(gain_m * 3.28084, 1),
        "loss_ft": round(loss_m * 3.28084, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpx", required=True)
    parser.add_argument("--out", default="processed_route.json")
    parser.add_argument("--spacing-m", type=float, default=120.0)
    parser.add_argument("--smooth-window", type=int, default=5)
    parser.add_argument("--deadband-m", type=float, default=3.0)
    args = parser.parse_args()




    raw = load_gpx(args.gpx)
    points = densify(raw, spacing_m=args.spacing_m)

    missing_before = count_missing_elevation(points)
    print(f"Missing elevation points before repair: {missing_before}")

    if missing_before == len(points):
        print("No usable GPX elevation found; fetching all elevations from OpenTopoData...")
        sample_elevation_api(points)
    else:
        print("Using GPX elevation where available...")
        if missing_before > 0:
            print("Filling missing elevation points from OpenTopoData...")
            sample_missing_elevation_api(points)

    remaining_missing = count_missing_elevation(points)
    print(f"Missing elevation points after API repair: {remaining_missing}")

    if remaining_missing > 0:
        print("Interpolating any remaining missing elevation values...")
        interpolate_remaining_null_elevations(points)

    remaining_missing = count_missing_elevation(points)
    print(f"Missing elevation points after interpolation: {remaining_missing}")

    smooth_elevation(points, window=args.smooth_window)



    rows = []
    max_mi = points[-1]["cum_mi"]
    for name, s, e in SEGMENTS:
        if s >= max_mi:
            continue
        e2 = min(e, max_mi)
        row = {"segment": name}
        row.update(section_stats(points, s, e2, deadband_m=args.deadband_m))
        rows.append(row)

    payload = {
        "source_gpx": args.gpx,
        "max_mile": points[-1]["cum_mi"],
        "points": points,
        "segments": rows,
        "settings": {
            "spacing_m": args.spacing_m,
            "smooth_window": args.smooth_window,
            "deadband_m": args.deadband_m
        }
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    print(f"Wrote {args.out}")
    print(f"Total miles: {points[-1]['cum_mi']:.2f}")
    print(f"Profile points: {len(points)}")


if __name__ == "__main__":
    main()