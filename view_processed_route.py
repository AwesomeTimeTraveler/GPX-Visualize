import json
import math
import argparse
import tempfile
from pathlib import Path

import plotly.graph_objects as go
import pandas as pd
import streamlit as st

from export_vectors import generate_vector_exports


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
            if points[i - 1]["ele"] is not None and points[i]["ele"] is not None:
                ele = points[i - 1]["ele"] + f * (points[i]["ele"] - points[i - 1]["ele"])
            return {"lat": lat, "lon": lon, "ele": ele, "cum_mi": target_mi}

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


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--json", default="sheltowee_processed.json")
    args, _ = parser.parse_known_args()

    with open(args.json, "r", encoding="utf-8") as f:
        data = json.load(f)

    points = data["points"]
    max_mile = float(data["max_mile"])

    st.set_page_config(layout="wide")
    st.title("Processed GPX Viewer")

    c1, c2 = st.columns([1, 3])

    with c1:
        st.write(f"Source: `{data['source_gpx']}`")
        st.write(f"Total southbound miles: **{max_mile:.2f}**")

        start_mi, end_mi = st.slider(
            "Select mile range",
            min_value=0.0,
            max_value=float(round(max_mile, 1)),
            value=(0.0, min(24.0, float(round(max_mile, 1)))),
            step=0.1
        )

        forest_path = st.text_input("Forest polygon file (GeoJSON preferred)", value="forest.geojson")

        section = extract_section(points, start_mi, end_mi)
        gain_m, loss_m = ascent_descent(section, deadband_m=data["settings"]["deadband_m"])

        st.metric("Distance (mi)", f"{abs(end_mi - start_mi):.2f}")
        st.metric("Gain (ft)", f"{gain_m * 3.28084:.0f}")
        st.metric("Loss (ft)", f"{loss_m * 3.28084:.0f}")

        st.subheader("Predefined segments")
        st.dataframe(pd.DataFrame(data["segments"]), use_container_width=True)

        st.subheader("Vector export")

        if st.button("Generate export bundle"):
            try:
                with tempfile.TemporaryDirectory() as td:
                    exports = generate_vector_exports(
                        processed_json_path=args.json,
                        forest_path=forest_path,
                        start_mile=start_mi,
                        end_mile=end_mi,
                        outdir=td,
                        route_simplify_m=20.0,
                        forest_simplify_m=80.0,
                        buffer_m=15000.0,
                        width_px=1800,
                    )
                st.session_state["vector_exports"] = exports
                st.success("SVG/GeoJSON bundle generated for current slider range.")
            except Exception as e:
                st.error(f"Export failed: {e}")

        exports = st.session_state.get("vector_exports", None)
        if exports:
            st.download_button(
                "Download composite_map.svg",
                data=exports["composite_map.svg"],
                file_name="composite_map.svg",
                mime="image/svg+xml",
            )
            st.download_button(
                "Download elevation_profile.svg",
                data=exports["elevation_profile.svg"],
                file_name="elevation_profile.svg",
                mime="image/svg+xml",
            )
            st.download_button(
                "Download all_layers.svg",
                data=exports["all_layers.svg"],
                file_name="all_layers.svg",
                mime="image/svg+xml",
            )
            st.download_button(
                "Download route_full.svg",
                data=exports["route_full.svg"],
                file_name="route_full.svg",
                mime="image/svg+xml",
            )
            st.download_button(
                "Download route_selected.svg",
                data=exports["route_selected.svg"],
                file_name="route_selected.svg",
                mime="image/svg+xml",
            )
            st.download_button(
                "Download forest_overlay.svg",
                data=exports["forest_overlay.svg"],
                file_name="forest_overlay.svg",
                mime="image/svg+xml",
            )
            st.download_button(
                "Download route_full.geojson",
                data=exports["route_full.geojson"],
                file_name="route_full.geojson",
                mime="application/geo+json",
            )
            st.download_button(
                "Download route_selected.geojson",
                data=exports["route_selected.geojson"],
                file_name="route_selected.geojson",
                mime="application/geo+json",
            )

    with c2:
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(
            x=[p["cum_mi"] for p in points],
            y=[p["ele"] for p in points],
            mode="lines",
            name="Elevation",
            connectgaps=True
        ))
        fig1.add_vrect(x0=start_mi, x1=end_mi, fillcolor="rgba(0,180,120,0.2)", line_width=0)
        fig1.add_vline(x=start_mi, line_dash="dash")
        fig1.add_vline(x=end_mi, line_dash="dash")
        fig1.update_layout(template="plotly_white", height=380, xaxis_title="Southbound mile", yaxis_title="Elevation (m)")
        st.plotly_chart(fig1, use_container_width=True)

        fig2 = go.Figure()
        fig2.add_trace(go.Scattergeo(
            lat=[p["lat"] for p in points],
            lon=[p["lon"] for p in points],
            mode="lines",
            line=dict(width=2),
            name="Full route"
        ))
        fig2.add_trace(go.Scattergeo(
            lat=[p["lat"] for p in section],
            lon=[p["lon"] for p in section],
            mode="lines",
            line=dict(width=5),
            name="Selected section"
        ))
        fig2.update_layout(
            template="plotly_white",
            height=500,
            geo=dict(
                fitbounds="locations",
                showcountries=False,
                showcoastlines=False,
                showland=True,
                landcolor="rgb(240,240,240)",
                subunitcolor="rgb(200,200,200)"
            )
        )
        st.plotly_chart(fig2, use_container_width=True)


if __name__ == "__main__":
    main()