"""Reusable Plotly charts, Folium maps, and KPI components for RESQ-AI."""

from __future__ import annotations

import folium
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from models.schemas import AssessmentPipelineResult
from utils.exporters import results_to_zone_summary_dataframe
from utils.sample_data import SAMPLE_FACILITIES


def render_kpi_card(label: str, value: str | int, subtitle: str = "", alert: bool = False) -> None:
    """Render a styled EOC KPI card matching Command v2.0."""
    sub_html = f'<div class="kpi-sub">{subtitle}</div>' if subtitle else ""
    alert_cls = " kpi-card-alert" if alert else ""
    st.markdown(
        f"""
        <div class="kpi-card{alert_cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_disaster_folium_map(
    results: list[AssessmentPipelineResult],
    facilities_gdf=None,
) -> folium.Map:
    """Build an interactive Folium map of geolocated disaster zones, OSRM routes, and Chennai OSM facilities."""
    geolocated = [r for r in results if r.geospatial.has_coordinates]

    if geolocated:
        avg_lat = sum(r.geospatial.latitude for r in geolocated if r.geospatial.latitude) / len(geolocated)
        avg_lon = sum(r.geospatial.longitude for r in geolocated if r.geospatial.longitude) / len(geolocated)
        center = [avg_lat, avg_lon]
        zoom = 12
    else:
        center = [12.98, 80.20]
        zoom = 11

    fmap = folium.Map(location=center, zoom_start=zoom, tiles="OpenStreetMap", name="OSM Dark Tactical")
    # Inject dark tactical CSS filter on OSM tiles (zero-watermark)
    fmap.get_root().header.add_child(
        folium.Element(
            "<style>.leaflet-tile-pane { filter: invert(92%) hue-rotate(180deg) brightness(94%) contrast(90%); }</style>"
        )
    )
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Satellite (Esri World Imagery)",
        overlay=False,
        control=True,
    ).add_to(fmap)

    # Add nearest matched emergency facilities + key shelters/fire stations
    fac_group = folium.FeatureGroup(name="Nearest Chennai Emergency Facilities (OSM)", show=True)
    added_facs: set[tuple[str, float, float]] = set()
    for res in geolocated:
        for fac in res.geospatial.nearest_facilities:
            key = (fac.name, fac.latitude, fac.longitude)
            if key in added_facs:
                continue
            added_facs.add(key)
            folium.Marker(
                location=[fac.latitude, fac.longitude],
                popup=folium.Popup(
                    f"<b>{fac.name}</b><br>Type: {fac.facility_type}<br>Dist: {fac.distance_km} km",
                    max_width=240,
                ),
                tooltip=f"{fac.name} ({fac.facility_type})",
                icon=folium.Icon(color="blue", icon="plus-sign"),
            ).add_to(fac_group)

    if not added_facs:
        fac_rows = (
            facilities_gdf.head(25).to_dict("records")
            if facilities_gdf is not None and not facilities_gdf.empty
            else SAMPLE_FACILITIES
        )
        for fac in fac_rows:
            ftype = fac.get("facility_type") or fac.get("type", "Facility")
            folium.Marker(
                location=[float(fac["latitude"]), float(fac["longitude"])],
                popup=folium.Popup(f"<b>{fac['name']}</b><br>Type: {ftype}", max_width=240),
                tooltip=f"{fac['name']} ({ftype})",
                icon=folium.Icon(color="blue", icon="plus-sign"),
            ).add_to(fac_group)
    fac_group.add_to(fmap)

    # Add OSRM / Fallback Evacuation Routes
    route_group = folium.FeatureGroup(name="OSRM Evacuation / Access Routes", show=True)
    for res in geolocated:
        if len(res.geospatial.route_coords) >= 2:
            folium.PolyLine(
                locations=res.geospatial.route_coords,
                color="#38BDF8",
                weight=3.5,
                opacity=0.85,
                tooltip=(
                    f"Route from {res.media.location_label}: "
                    f"{res.geospatial.route_distance_km} km ({res.geospatial.route_source})"
                ),
            ).add_to(route_group)
    route_group.add_to(fmap)

    # Add Assessed Disaster Zones layer
    zone_group = folium.FeatureGroup(name="Assessed Disaster Zones", show=True)
    color_map = {"High": "red", "Medium": "orange", "Low": "green"}

    for res in geolocated:
        lat = res.geospatial.latitude
        lon = res.geospatial.longitude
        if lat is None or lon is None:
            continue
        prio = res.risk.priority.value
        pin_color = color_map.get(prio, "gray")
        popup_html = (
            f"<b>{res.media.location_label}</b><br>"
            f"File: {res.media.filename}<br>"
            f"Priority: <b>{prio}</b> ({res.risk.priority_score}/100)<br>"
            f"Damage: {res.damage.damage_level.value}<br>"
            f"Flood Coverage: {res.interpretation.water_coverage_pct:.1f}%<br>"
            f"Access: {res.geospatial.accessibility.value}<br>"
            f"People: {res.interpretation.class_counts.get('person', 0)} | "
            f"Vehicles: {res.interpretation.class_counts.get('vehicle', 0)}"
        )
        folium.CircleMarker(
            location=[lat, lon],
            radius=11 if prio == "High" else 9,
            color=pin_color,
            fill=True,
            fill_color=pin_color,
            fill_opacity=0.75,
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"{res.media.location_label} [{prio}]",
        ).add_to(zone_group)
    zone_group.add_to(fmap)

    folium.LayerControl().add_to(fmap)
    return fmap


def build_priority_chart(results: list[AssessmentPipelineResult]) -> go.Figure:
    """Create a Plotly bar chart of assessed zones by Priority Level."""
    counts = {"High": 0, "Medium": 0, "Low": 0}
    for r in results:
        counts[r.risk.priority.value] = counts.get(r.risk.priority.value, 0) + 1

    fig = go.Figure(
        data=[
            go.Bar(
                x=list(counts.keys()),
                y=list(counts.values()),
                marker_color=["#EF4444", "#F59E0B", "#22C55E"],
                text=list(counts.values()),
                textposition="auto",
            )
        ]
    )
    fig.update_layout(
        title="Priority Distribution",
        paper_bgcolor="#0B172A",
        plot_bgcolor="#0B172A",
        font=dict(color="#E2E8F0"),
        height=240,
        margin=dict(l=16, r=16, t=38, b=16),
        xaxis_title="",
        yaxis_title="",
    )
    return fig


def build_detections_chart(results: list[AssessmentPipelineResult]) -> go.Figure:
    """Create a Plotly bar chart of total detected objects across all assessed items."""
    totals = {"person": 0, "vehicle": 0, "building": 0, "flooded_area": 0}
    for r in results:
        for k in totals:
            totals[k] += r.interpretation.class_counts.get(k, 0)

    labels = ["People", "Vehicles", "Buildings", "Flooded Zones"]
    values = [totals["person"], totals["vehicle"], totals["building"], totals["flooded_area"]]
    colors = ["#38BDF8", "#22C55E", "#FACC15", "#EF4444"]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=colors,
                text=values,
                textposition="auto",
            )
        ]
    )
    fig.update_layout(
        title="Detected Objects & Flood Features",
        paper_bgcolor="#0B172A",
        plot_bgcolor="#0B172A",
        font=dict(color="#E2E8F0"),
        height=240,
        margin=dict(l=16, r=16, t=38, b=16),
        xaxis_title="",
        yaxis_title="",
    )
    return fig


def build_zone_risk_comparison_chart(results: list[AssessmentPipelineResult]) -> go.Figure:
    """Compare Damage Score vs Priority Score per assessed zone."""
    df = results_to_zone_summary_dataframe(results)
    fig = px.bar(
        df,
        x="location_label",
        y=["damage_score", "priority_score"],
        barmode="group",
        title="Damage Score vs. Priority Score by Zone",
        color_discrete_sequence=["#38BDF8", "#F59E0B"],
    )
    fig.update_layout(
        paper_bgcolor="#0D1B2E",
        plot_bgcolor="#0D1B2E",
        font=dict(color="#E2E8F0"),
        height=320,
        margin=dict(l=20, r=20, t=45, b=35),
        xaxis_title="",
        yaxis_title="Score (0-100)",
        legend_title="Metric",
    )
    return fig
