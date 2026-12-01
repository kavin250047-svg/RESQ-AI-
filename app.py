"""RESQ-AI: Agentic AI-Powered Disaster Assessment & Emergency Response Platform.

Streamlit EOC Command v2.0 application matching the localhost:8000 tactical interface.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from agents.orchestrator import DisasterOrchestrator
from config.settings import BASE_DIR, AppConfig, DISASTER_PROFILES, DisasterType
from models.schemas import AssessmentPipelineResult, MediaInput
from services.dataset_service import DatasetService
from services.disaster_feed_service import DisasterFeedService
from services.gnss_service import GNSSService, evaluate_positional_accuracy
from ui.components import (
    build_detections_chart,
    build_disaster_folium_map,
    build_priority_chart,
    build_zone_risk_comparison_chart,
    render_kpi_card,
)
from ui.styles import inject_eoc_styles, priority_badge_html
from utils.exporters import (
    export_detections_csv,
    export_results_geojson,
    generate_markdown_report,
    results_to_detections_dataframe,
    results_to_zone_summary_dataframe,
)
from utils.logger import get_logger
from utils.validators import (
    sanitize_filename,
    validate_coordinates,
    validate_csv_dataframe,
    validate_file_extension,
    validate_file_size,
)

logger = get_logger("resq_ai.app")

st.set_page_config(
    page_title="RESQ-AI • Emergency Operations Centre",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_VIEWS = [
    "Command Overview",
    "Disaster Data Input",
    "5-Agent AI Vision",
    "Geo, OSRM & NavIC",
    "Response & Exports",
    "API & Dataset Status",
]


@st.cache_resource
def get_orchestrator(config: AppConfig) -> DisasterOrchestrator:
    return DisasterOrchestrator(config)


@st.cache_data(ttl=600)
def get_cached_gdacs_alerts() -> dict:
    return DisasterFeedService().get_india_flood_alerts(limit=5)


def init_session_state(orchestrator: DisasterOrchestrator) -> None:
    if "active_view" not in st.session_state:
        st.session_state["active_view"] = "Command Overview"
    if "selected_disaster" not in st.session_state:
        st.session_state["selected_disaster"] = DisasterType.FLOOD
    if "queued_inputs" not in st.session_state:
        st.session_state["queued_inputs"] = []
    if "assessment_results" not in st.session_state:
        # Auto-load initial situation matching localhost:8000 behavior
        items = DatasetService().load_real_floodnet_bundle()
        st.session_state["queued_inputs"] = items
        st.session_state["assessment_results"] = orchestrator.process_batch(
            items, disaster_type=st.session_state["selected_disaster"]
        )


def render_topbar(view_title: str, orchestrator: DisasterOrchestrator) -> None:
    cv_backend = orchestrator.vision_service.active_backend.upper()
    fac_count = len(orchestrator.geo_service.facilities_gdf)
    w = orchestrator.weather_service.get_weather(13.0827, 80.2707)
    weather_txt = (
        f"Chennai: {w.temperature_c}°C • {w.rainfall_alert} • "
        f"24h Rain: {w.next_24h_precip_mm} mm ({w.source})"
    )
    st.markdown(
        f"""
        <div class="eoc-topbar">
            <div class="eoc-topbar-left">
                <h1 class="eoc-view-title">{view_title}</h1>
                <span class="pill-live">CV: {cv_backend}</span>
                <span class="pill-info">OSM: {fac_count} Facilities</span>
            </div>
            <div class="weather-chip">{weather_txt}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(orchestrator: DisasterOrchestrator) -> str:
    with st.sidebar:
        st.markdown(
            """
            <div class="eoc-brand">
                <div class="eoc-brand-mark">R</div>
                <div>
                    <div class="eoc-brand-title">RESQ-AI</div>
                    <div class="eoc-brand-sub">EOC Command v2.0</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            options=NAV_VIEWS,
            index=NAV_VIEWS.index(st.session_state["active_view"]),
            label_visibility="collapsed",
        )
        st.session_state["active_view"] = page

        st.divider()
        disaster_labels = {dt: str(DISASTER_PROFILES[dt]["label"]) for dt in DisasterType}
        chosen_dt = st.selectbox(
            "Disaster Profile",
            options=list(DisasterType),
            format_func=lambda d: disaster_labels[d],
            index=0,
        )
        st.session_state["selected_disaster"] = chosen_dt

        if st.button("Load FloodNet + Chennai Data", width="stretch", type="primary"):
            items = DatasetService().load_real_floodnet_bundle()
            with st.spinner("Running 5-Agent Pipeline (YOLOv8n + Open-Meteo + Chennai OSM)..."):
                results = orchestrator.process_batch(items, disaster_type=chosen_dt)
            st.session_state["queued_inputs"] = items
            st.session_state["assessment_results"] = results
            st.session_state["active_view"] = "Command Overview"
            st.rerun()

        if st.button("Load Synthetic Demo", width="stretch"):
            items = DatasetService().load_demo_bundle()
            with st.spinner("Running 5-Agent Pipeline on Synthetic Demo..."):
                results = orchestrator.process_batch(items, disaster_type=chosen_dt)
            st.session_state["queued_inputs"] = items
            st.session_state["assessment_results"] = results
            st.session_state["active_view"] = "Command Overview"
            st.rerun()

        st.divider()
        st.caption(
            f"EOC Online • CV: `{orchestrator.vision_service.active_backend}` • "
            f"Zones: `{len(st.session_state['assessment_results'])}`"
        )

    return page


def page_overview(results: list[AssessmentPipelineResult], orchestrator: DisasterOrchestrator) -> None:
    high_cnt = sum(1 for r in results if r.risk.priority.value == "High")
    people_cnt = sum(r.interpretation.class_counts.get("person", 0) for r in results)
    avg_water = round(
        sum(r.interpretation.water_coverage_pct for r in results) / max(1, len(results)), 1
    )
    geolocated_cnt = sum(1 for r in results if r.geospatial.has_coordinates)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Assessed Zones", len(results), f"{geolocated_cnt} geolocated")
    with c2:
        render_kpi_card("High Priority Zones", high_cnt, "Immediate rescue attention", alert=True)
    with c3:
        render_kpi_card(
            "People Detected",
            people_cnt,
            f"{orchestrator.vision_service.active_backend.upper()} / Telemetry",
        )
    with c4:
        render_kpi_card("Mean Flood Coverage", f"{avg_water}%", "OpenCV HSV segmentation")

    col_left, col_right = st.columns([1.4, 1.0])
    with col_left:
        st.markdown("#### Tactical Situation Map (OSM Dark + Esri Satellite)")
        fmap = build_disaster_folium_map(results, orchestrator.geo_service.facilities_gdf)
        components.html(fmap.get_root().render(), height=430)
    with col_right:
        st.plotly_chart(build_priority_chart(results), width="stretch")
        st.plotly_chart(build_detections_chart(results), width="stretch")

    st.plotly_chart(build_zone_risk_comparison_chart(results), width="stretch")

    gdacs = get_cached_gdacs_alerts()
    st.markdown(f"#### Live India Flood Alerts ({gdacs.get('source', 'GDACS')})")
    alerts = gdacs.get("alerts", [])
    if not alerts:
        st.caption("No active India flood alerts returned or feed offline.")
    else:
        for a in alerts:
            st.markdown(
                f'<div class="eoc-card"><strong>[{a.get("alert_level")}] {a.get("name")}</strong> — '
                f'{a.get("severity") or "Flood event"} ({a.get("from_date")})</div>',
                unsafe_allow_html=True,
            )


def page_data_input(config: AppConfig, orchestrator: DisasterOrchestrator) -> None:
    st.markdown("#### Multi-Format Disaster Data Input")
    st.caption("Upload UAV/satellite images, drone videos, or CSV telemetry files. Multiple files supported.")

    if "manual_lat_val" not in st.session_state:
        st.session_state["manual_lat_val"] = ""
    if "manual_lon_val" not in st.session_state:
        st.session_state["manual_lon_val"] = ""

    col_a, col_b, col_c, col_d = st.columns([1.4, 1.0, 1.0, 0.8])
    with col_a:
        manual_location = st.text_input("Location / Address", value="Velachery, Chennai")
    with col_b:
        manual_lat = st.text_input("Latitude (Optional)", key="manual_lat_val")
    with col_c:
        manual_lon = st.text_input("Longitude (Optional)", key="manual_lon_val")
    with col_d:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        if st.button("Geocode (OSM)", width="stretch"):
            g_lat, g_lon, g_src = orchestrator.geo_service.geocode_place(manual_location)
            if g_lat is not None and g_lon is not None:
                st.session_state["manual_lat_val"] = str(g_lat)
                st.session_state["manual_lon_val"] = str(g_lon)
                st.rerun()
            else:
                st.warning(f"Geocoding returned no match ({g_src}).")

    sample_vid = BASE_DIR / "datasets" / "sample_uav_flood_clip.mp4"
    if sample_vid.exists():
        if st.button("Run Sample UAV Flood Video (MP4)", width="content"):
            vid_item = MediaInput(
                item_id="VID-SAMPLE-001",
                filename=sample_vid.name,
                media_type="video",
                source_tag="floodnet_video_sample",
                latitude=12.9752,
                longitude=80.2215,
                location_label="Velachery Flood UAV Recon Clip",
                video_path=str(sample_vid),
            )
            with st.spinner("Sampling video keyframes & running YOLOv8n + 5-Agent Pipeline..."):
                results = orchestrator.process_batch(
                    [vid_item], disaster_type=st.session_state["selected_disaster"]
                )
            st.session_state["queued_inputs"] = [vid_item]
            st.session_state["assessment_results"] = results
            st.session_state["active_view"] = "5-Agent AI Vision"
            st.rerun()

    uploaded_files = st.file_uploader(
        "Select or drop disaster images, UAV videos, or CSV telemetry files",
        type=["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "mp4", "avi", "mov", "mkv", "csv"],
        accept_multiple_files=True,
    )

    new_inputs: list[MediaInput] = []
    if uploaded_files:
        dataset_svc = DatasetService()
        v_lat, v_lon = validate_coordinates(manual_lat or None, manual_lon or None)

        for idx, uf in enumerate(uploaded_files, start=1):
            clean_name = sanitize_filename(uf.name)
            ext_ok, media_type = validate_file_extension(clean_name)
            size_ok, size_msg = validate_file_size(uf.size, config.max_upload_mb)

            if not ext_ok or not size_ok:
                st.error(f"Rejected `{clean_name}`: {size_msg if not size_ok else 'Unsupported file type'}")
                continue

            if media_type == "image":
                new_inputs.append(
                    MediaInput(
                        item_id=f"UPL-IMG-{idx:03d}",
                        filename=clean_name,
                        media_type="image",
                        source_tag="uploaded",
                        latitude=v_lat,
                        longitude=v_lon,
                        location_label=manual_location.strip() or clean_name,
                        image_bytes=uf.read(),
                    )
                )
            elif media_type == "video":
                suffix = Path(clean_name).suffix
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uf.read())
                    tmp_path = tmp.name
                new_inputs.append(
                    MediaInput(
                        item_id=f"UPL-VID-{idx:03d}",
                        filename=clean_name,
                        media_type="video",
                        source_tag="uploaded",
                        latitude=v_lat,
                        longitude=v_lon,
                        location_label=manual_location.strip() or clean_name,
                        video_path=tmp_path,
                    )
                )
            elif media_type == "csv":
                try:
                    df = pd.read_csv(uf)
                    csv_ok, csv_msg = validate_csv_dataframe(df)
                    if not csv_ok:
                        st.error(f"CSV `{clean_name}` invalid: {csv_msg}")
                        continue
                    new_inputs.extend(dataset_svc.csv_dataframe_to_media_inputs(df, clean_name, "uploaded"))
                except Exception as exc:
                    st.error(f"Failed to parse CSV `{clean_name}`: {exc}")

        if new_inputs:
            st.success(f"Validated {len(new_inputs)} input item(s).")
            img_previews = [m for m in new_inputs if m.media_type == "image" and m.image_bytes]
            if img_previews:
                cols = st.columns(min(4, len(img_previews)))
                for i, item in enumerate(img_previews[:8]):
                    with cols[i % len(cols)]:
                        st.image(item.image_bytes, caption=item.filename, width="stretch")

            if st.button("Run 5-Agent Assessment on Uploaded Files", type="primary"):
                with st.spinner("Executing 5-Agent Assessment Pipeline..."):
                    try:
                        results = orchestrator.process_batch(
                            new_inputs, disaster_type=st.session_state["selected_disaster"]
                        )
                    finally:
                        for item in new_inputs:
                            if item.video_path:
                                Path(item.video_path).unlink(missing_ok=True)
                st.session_state["queued_inputs"] = new_inputs
                st.session_state["assessment_results"] = results
                st.session_state["active_view"] = "5-Agent AI Vision"
                st.rerun()


def page_ai_analysis(results: list[AssessmentPipelineResult]) -> None:
    st.markdown("#### 5-Agent Pipeline Inspection")
    if not results:
        st.info("No assessed zones yet.")
        return

    labels = [f"{r.media.item_id} — {r.media.location_label} ({r.risk.priority.value})" for r in results]
    selected_idx = st.selectbox("Select Assessed Zone", range(len(results)), format_func=lambda i: labels[i])
    res = results[selected_idx]

    st.markdown(
        f"{priority_badge_html(res.risk.priority.value)} &nbsp; "
        f"**Damage:** `{res.damage.damage_level.value}` ({res.damage.damage_score}/100) &nbsp; "
        f"**CV Backend:** `{res.interpretation.cv_backend}`",
        unsafe_allow_html=True,
    )

    col_img, col_det = st.columns([1.2, 1.0])
    with col_img:
        if res.interpretation.annotated_image_bytes:
            st.image(
                res.interpretation.annotated_image_bytes,
                caption=f"Annotated Detections: {res.media.filename}",
                width="stretch",
            )
        else:
            st.info("No image frame available (CSV telemetry record).")

    with col_det:
        st.markdown(
            f'<div class="eoc-card"><div class="eoc-card-title">1. Image Interpretation Agent</div>'
            f"<p>{res.interpretation.summary}</p></div>",
            unsafe_allow_html=True,
        )
        inds = "".join(f"<li>{i}</li>" for i in res.damage.indicators)
        st.markdown(
            f'<div class="eoc-card"><div class="eoc-card-title">2. Damage Assessment Agent</div>'
            f"<p>{res.damage.explanation}</p><ul>{inds}</ul>"
            f"<small style='color:#94A3B8;'>Confidence Limits: {res.damage.confidence_limitations}</small></div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="eoc-card"><div class="eoc-card-title">4. Risk Prioritisation Agent</div>'
            f"<p>{res.risk.rationale}</p></div>",
            unsafe_allow_html=True,
        )

    st.markdown("#### Agent Execution Trace")
    trace_df = pd.DataFrame(
        [
            {
                "Agent": t.agent_name,
                "Status": t.status.upper(),
                "Duration (ms)": t.duration_ms,
                "Details": t.message,
            }
            for t in res.traces
        ]
    )
    st.dataframe(trace_df, width="stretch", hide_index=True)


def page_geospatial(results: list[AssessmentPipelineResult], orchestrator: DisasterOrchestrator) -> None:
    st.markdown("#### Geospatial Accessibility, OSRM Routing & Nearest Chennai Facilities")
    if results:
        no_gps = [r for r in results if not r.geospatial.has_coordinates]
        if no_gps:
            st.warning(
                f"{len(no_gps)} record(s) have no GPS coordinates and are excluded from map pins "
                "(RESQ-AI never invents coordinates)."
            )

        fmap = build_disaster_folium_map(results, orchestrator.geo_service.facilities_gdf)
        components.html(fmap.get_root().render(), height=460)

        for res in results:
            with st.expander(
                f"{res.media.location_label} — {res.geospatial.accessibility.value}",
                expanded=(res.risk.priority.value == "High"),
            ):
                coords_txt = (
                    f"{res.geospatial.latitude:.5f}, {res.geospatial.longitude:.5f} ({res.geospatial.coordinate_source})"
                    if res.geospatial.has_coordinates
                    else "Unavailable (not invented)"
                )
                st.write(f"**Coordinates:** {coords_txt}")
                st.write(f"**Weather & Rainfall:** {res.geospatial.weather_summary}")
                st.write(f"**Road & Access Notes:** {res.geospatial.road_status_notes}")
                if res.geospatial.route_distance_km is not None:
                    dur_txt = (
                        f" (~{res.geospatial.route_duration_min} min)"
                        if res.geospatial.route_duration_min is not None
                        else ""
                    )
                    st.write(
                        f"**Nearest Facility Route ({res.geospatial.route_source}):** "
                        f"{res.geospatial.route_distance_km} km{dur_txt}"
                    )
                if res.geospatial.nearest_facilities:
                    fac_df = pd.DataFrame(
                        [
                            {
                                "Facility": f.name,
                                "Type": f.facility_type,
                                "Distance (km)": f.distance_km,
                                "Latitude": f.latitude,
                                "Longitude": f.longitude,
                            }
                            for f in res.geospatial.nearest_facilities
                        ]
                    )
                    st.dataframe(fac_df, width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### NavIC-Compatible GNSS (NMEA 0183 / GPX) & 10m Accuracy Evaluator")
    st.caption(
        "Parses NMEA `$GIGGA`/`$GNGGA`/`$GNRMC` and GPX tracks. Live NavIC reception requires a compatible L5/S-band receiver."
    )
    gnss_svc = GNSSService()
    col_g1, col_g2 = st.columns([1.2, 1.0])
    with col_g1:
        gnss_file = st.file_uploader("Upload NMEA (.nmea/.txt) or GPX (.gpx) Track", type=["nmea", "txt", "gpx"])
        use_sample_nmea = st.checkbox("Load Sample NavIC/Multi-GNSS UAV NMEA Track", value=True)
    with col_g2:
        gt_lat = st.number_input("Reference Ground Truth Lat", value=12.975200, format="%.6f")
        gt_lon = st.number_input("Reference Ground Truth Lon", value=80.221500, format="%.6f")

    points = []
    if gnss_file is not None:
        raw_txt = gnss_file.read().decode("utf-8", errors="ignore")
        points = (
            gnss_svc.parse_gpx(raw_txt, is_hardware_verified=False)
            if gnss_file.name.lower().endswith(".gpx")
            else gnss_svc.parse_nmea(raw_txt, is_hardware_verified=False)
        )
    elif use_sample_nmea:
        sample_path = BASE_DIR / "datasets" / "sample_navic_uav_track.nmea"
        if sample_path.exists():
            points = gnss_svc.parse_nmea(sample_path.read_text(encoding="utf-8"), is_hardware_verified=False)

    if points:
        gnss_df = pd.DataFrame(
            [
                {
                    "Latitude": p.latitude,
                    "Longitude": p.longitude,
                    "Altitude (m)": p.altitude_m,
                    "Timestamp": p.timestamp,
                    "Constellation": p.constellation,
                    "HDOP": p.hdop,
                    "Hardware Verified": p.is_hardware_verified,
                }
                for p in points
            ]
        )
        st.dataframe(gnss_df, width="stretch", hide_index=True)
        eval_res = evaluate_positional_accuracy(
            [(points[0].latitude, points[0].longitude)],
            [(gt_lat, gt_lon)],
            target_error_m=10.0,
        )
        st.info(
            f"First Fix Error vs Ground Truth: **{eval_res['mean_error_m']} m** "
            f"(Target <= 10.0 m: **{'PASS' if eval_res['meets_10m_target'] else 'EXCEEDS TARGET'}**)"
        )


def page_response_and_reports(results: list[AssessmentPipelineResult]) -> None:
    if not results:
        st.info("No assessment results yet.")
        return

    st.markdown(
        f'<div class="disclaimer-box"><strong>AI DECISION SUPPORT NOTICE:</strong> '
        f"{results[0].response.decision_support_disclaimer}</div>",
        unsafe_allow_html=True,
    )

    st.markdown("#### Export Assessment Records & Reports")
    csv_bytes = export_detections_csv(results)
    geojson_bytes, geo_cnt, skipped_cnt = export_results_geojson(results)
    report_md = generate_markdown_report(results)

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            "Download Detections (CSV)",
            data=csv_bytes,
            file_name="resq_ai_detections.csv",
            mime="text/csv",
            width="stretch",
            type="primary",
        )
    with d2:
        st.download_button(
            f"Download GeoJSON ({geo_cnt} mapped)",
            data=geojson_bytes,
            file_name="resq_ai_assessments.geojson",
            mime="application/geo+json",
            width="stretch",
            type="primary",
        )
        if skipped_cnt > 0:
            st.caption(f"{skipped_cnt} unmapped item(s) omitted.")
    with d3:
        st.download_button(
            "Download Assessment Report (MD)",
            data=report_md.encode("utf-8"),
            file_name="resq_ai_disaster_report.md",
            mime="text/markdown",
            width="stretch",
        )

    st.divider()
    for res in results:
        with st.expander(
            f"[{res.risk.priority.value} Priority] {res.media.location_label}",
            expanded=(res.risk.priority.value == "High"),
        ):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**Teams**")
                for t in res.response.recommended_teams:
                    st.markdown(f"- {t}")
            with c2:
                st.markdown("**Equipment**")
                for e in res.response.recommended_equipment:
                    st.markdown(f"- {e}")
            with c3:
                st.markdown("**Supplies**")
                for s in res.response.recommended_supplies:
                    st.markdown(f"- {s}")
            st.write(f"**Route Guidance:** {res.response.route_guidance}")

    st.divider()
    st.markdown("#### Zone & Detection History")
    st.dataframe(results_to_zone_summary_dataframe(results), width="stretch", hide_index=True)
    det_df = results_to_detections_dataframe(results)
    if not det_df.empty:
        st.dataframe(det_df, width="stretch", hide_index=True)


def page_api_status(config: AppConfig, orchestrator: DisasterOrchestrator) -> None:
    st.markdown("#### Integrated APIs, Datasets & Model Backends")
    apis = {
        "opencv_hsv": True,
        "yolov8n": orchestrator.vision_service.active_backend == "yolov8n",
        "open_meteo_weather": True,
        "osm_overpass_facilities": True,
        "osrm_routing": True,
        "nominatim_geocoding": True,
        "gdacs_disaster_feed": True,
        "gemini_multimodal": orchestrator.gemini_service.is_live_ready,
    }
    cols = st.columns(4)
    for idx, (name, enabled) in enumerate(apis.items()):
        with cols[idx % 4]:
            status_txt = "Active / Configured" if enabled else "Not Configured (Safe Fallback)"
            st.markdown(
                f'<div class="eoc-card"><div class="eoc-card-title">{name}</div>'
                f"<p style='font-size:0.82rem;margin:0;'>{status_txt}</p></div>",
                unsafe_allow_html=True,
            )

    st.divider()
    st.markdown("#### Optional API Keys (Gemini & Google Maps)")
    st.caption("All core OSM, OSRM, Open-Meteo, GDACS & YOLOv8n APIs run without keys.")
    with st.form("api_keys_form"):
        c1, c2 = st.columns(2)
        with c1:
            gem_key = st.text_input("GEMINI_API_KEY (Optional)", type="password")
        with c2:
            maps_key = st.text_input("GOOGLE_MAPS_API_KEY (Optional)", type="password")
        submitted = st.form_submit_button("Apply Keys (Session)", type="primary")
        if submitted:
            if gem_key.strip():
                os.environ["GEMINI_API_KEY"] = gem_key.strip()
                orchestrator.gemini_service._api_key = gem_key.strip()
                orchestrator.gemini_service._auth_blocked_reason = None
            if maps_key.strip():
                os.environ["GOOGLE_MAPS_API_KEY"] = maps_key.strip()
                orchestrator.geo_service._maps_api_key = maps_key.strip()
            st.success("Session API keys updated.")


def main() -> None:
    config = AppConfig.from_env()
    orchestrator = get_orchestrator(config)
    init_session_state(orchestrator)
    inject_eoc_styles()
    page = render_sidebar(orchestrator)
    render_topbar(page, orchestrator)
    results: list[AssessmentPipelineResult] = st.session_state["assessment_results"]

    if page == "Command Overview":
        page_overview(results, orchestrator)
    elif page == "Disaster Data Input":
        page_data_input(config, orchestrator)
    elif page == "5-Agent AI Vision":
        page_ai_analysis(results)
    elif page == "Geo, OSRM & NavIC":
        page_geospatial(results, orchestrator)
    elif page == "Response & Exports":
        page_response_and_reports(results)
    elif page == "API & Dataset Status":
        page_api_status(config, orchestrator)


if __name__ == "__main__":
    main()
