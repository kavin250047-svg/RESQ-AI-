"""RESQ-AI: Agentic AI-Powered Disaster Assessment & Emergency Response Platform.

Main Streamlit Emergency Operations Centre (EOC) web application.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from agents.orchestrator import DisasterOrchestrator
from config.settings import BASE_DIR, AppConfig, DISASTER_PROFILES, DisasterType
from models.schemas import AssessmentPipelineResult, MediaInput
from services.dataset_service import DatasetService
from services.gnss_service import GNSSService, evaluate_positional_accuracy
from services.weather_service import WeatherService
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
    page_title="RESQ-AI | Disaster Assessment EOC",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_orchestrator(config: AppConfig) -> DisasterOrchestrator:
    return DisasterOrchestrator(config)


def init_session_state() -> None:
    if "queued_inputs" not in st.session_state:
        st.session_state["queued_inputs"] = []
    if "assessment_results" not in st.session_state:
        st.session_state["assessment_results"] = []
    if "selected_disaster" not in st.session_state:
        st.session_state["selected_disaster"] = DisasterType.FLOOD


def render_header(config: AppConfig, orchestrator: DisasterOrchestrator) -> None:
    cv_backend = orchestrator.vision_service.active_backend
    mode_badge = (
        '<span class="mode-badge-mock">MOCK MODE ACTIVE • SIMULATED RESULTS</span>'
        if config.mock_mode
        else f'<span class="mode-badge-live">HYBRID LIVE • CV: {cv_backend.upper()} • OSM &amp; OPEN-METEO</span>'
    )
    st.markdown(
        f"""
        <div class="eoc-header">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div>
                    <div class="eoc-title">RESQ-AI • Emergency Operations Centre</div>
                    <p class="eoc-subtitle">
                        Agentic AI Disaster Assessment, Geospatial Reasoning &amp; Emergency Response Platform
                    </p>
                </div>
                <div>{mode_badge}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(config: AppConfig, orchestrator: DisasterOrchestrator) -> str:
    with st.sidebar:
        st.markdown("### Navigation")
        page = st.radio(
            "Select EOC Module",
            options=[
                "Dashboard Overview",
                "Disaster Data Input",
                "AI Agent Analysis",
                "Geospatial & Accessibility Map",
                "Emergency Response & Reports",
                "Detection History",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("### Disaster Profile")
        disaster_labels = {
            dt: str(DISASTER_PROFILES[dt]["label"]) for dt in DisasterType
        }
        chosen_dt = st.selectbox(
            "Active Disaster Focus",
            options=list(DisasterType),
            format_func=lambda d: disaster_labels[d],
            index=0,
        )
        st.session_state["selected_disaster"] = chosen_dt
        if chosen_dt != DisasterType.FLOOD:
            st.info(
                "Flood Disaster Response is the primary active profile. "
                "Other disaster profiles use the extensible pipeline with flood heuristics."
            )

        st.divider()
        st.markdown("### System & API Status")
        st.caption(f"**CV Backend:** `{orchestrator.vision_service.active_backend}`")
        st.caption(f"**Facilities:** `{orchestrator.geo_service.facilities_source}`")
        st.caption(
            f"**Gemini API:** {'Configured' if config.gemini_api_key_configured else 'Not set (Local/Mock)'}"
        )
        st.caption("**Weather API:** Open-Meteo (No key required)")
        st.caption("**Routing:** OSRM + Haversine fallback")
        st.caption(f"**Assessed Zones:** {len(st.session_state['assessment_results'])}")

        if st.button("Load FloodNet + Chennai Dataset", width="stretch", type="primary"):
            dataset_svc = DatasetService()
            real_items = dataset_svc.load_real_floodnet_bundle()
            with st.spinner("Running 5-Agent Pipeline (YOLOv8n + Open-Meteo + Chennai OSM)..."):
                results = orchestrator.process_batch(
                    real_items, disaster_type=st.session_state["selected_disaster"]
                )
            st.session_state["queued_inputs"] = real_items
            st.session_state["assessment_results"] = results
            st.success(f"Assessed {len(results)} FloodNet & Chennai zones.")
            st.rerun()

        if st.button("Load Synthetic Demo", width="stretch"):
            dataset_svc = DatasetService()
            demo_items = dataset_svc.load_demo_bundle()
            with st.spinner("Running 5-Agent Pipeline on Synthetic Demo..."):
                results = orchestrator.process_batch(
                    demo_items, disaster_type=st.session_state["selected_disaster"]
                )
            st.session_state["queued_inputs"] = demo_items
            st.session_state["assessment_results"] = results
            st.success(f"Loaded and assessed {len(results)} synthetic demo zones.")
            st.rerun()

        if st.button("Clear Session Data", width="stretch"):
            st.session_state["queued_inputs"] = []
            st.session_state["assessment_results"] = []
            st.rerun()

    return page


def page_overview(results: list[AssessmentPipelineResult], orchestrator: DisasterOrchestrator) -> None:
    w_ctx = orchestrator.weather_service.get_weather(13.0827, 80.2707)
    st.info(
        f"**Chennai Weather & Rainfall ({w_ctx.source}):** {w_ctx.rainfall_alert} | "
        f"Temp: {w_ctx.temperature_c}°C | Current Rain: {w_ctx.current_precip_mm} mm/h | "
        f"24h Forecast: {w_ctx.next_24h_precip_mm} mm | Wind: {w_ctx.wind_speed_kmh} km/h"
    )

    if not results:
        st.info(
            "No disaster assessments have been run yet. Click **Load FloodNet + Chennai Dataset** "
            "in the sidebar to run real YOLOv8n + Open-Meteo + Chennai OSM analysis, or upload files in **Disaster Data Input**."
        )
        return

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
        render_kpi_card("High Priority Zones", high_cnt, "Immediate rescue attention")
    with c3:
        render_kpi_card(
            "People Detected",
            people_cnt,
            f"CV: {orchestrator.vision_service.active_backend.upper()}",
        )
    with c4:
        render_kpi_card("Mean Flood Coverage", f"{avg_water}%", "OpenCV HSV segmentation")

    col_left, col_right = st.columns([1.35, 1.0])
    with col_left:
        st.subheader("Live Situation Map (Chennai OSM & OSRM Routes)")
        fmap = build_disaster_folium_map(results, orchestrator.geo_service.facilities_gdf)
        components.html(fmap.get_root().render(), height=380)
    with col_right:
        st.plotly_chart(build_priority_chart(results), width="stretch")
        st.plotly_chart(build_detections_chart(results), width="stretch")

    st.plotly_chart(build_zone_risk_comparison_chart(results), width="stretch")


def page_data_input(config: AppConfig, orchestrator: DisasterOrchestrator) -> None:
    st.subheader("Disaster Data Input & Preview")
    st.caption(
        "Upload UAV/satellite images, drone videos, or field telemetry CSV files. "
        "Multiple files are supported."
    )

    if "manual_lat_val" not in st.session_state:
        st.session_state["manual_lat_val"] = ""
    if "manual_lon_val" not in st.session_state:
        st.session_state["manual_lon_val"] = ""

    col_a, col_b, col_c, col_d = st.columns([1.4, 1.0, 1.0, 0.8])
    with col_a:
        manual_location = st.text_input("Location Label / Address", value="Velachery, Chennai")
    with col_b:
        manual_lat = st.text_input("Optional Latitude (e.g., 12.9752)", key="manual_lat_val")
    with col_c:
        manual_lon = st.text_input("Optional Longitude (e.g., 80.2215)", key="manual_lon_val")
    with col_d:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        if st.button("Geocode (OSM)", width="stretch"):
            g_lat, g_lon, g_src = orchestrator.geo_service.geocode_place(manual_location)
            if g_lat is not None and g_lon is not None:
                st.session_state["manual_lat_val"] = str(g_lat)
                st.session_state["manual_lon_val"] = str(g_lon)
                st.success(f"Geocoded: {g_lat}, {g_lon}")
                st.rerun()
            else:
                st.warning(f"Geocoding returned no match ({g_src}).")

    sample_vid = BASE_DIR / "datasets" / "sample_uav_flood_clip.mp4"
    if sample_vid.exists():
        if st.button("Run Sample UAV Flood Video Clip (MP4)", width="content"):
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
            st.success("Video keyframe analysis complete.")
            st.rerun()

    uploaded_files = st.file_uploader(
        "Upload Images (JPG/PNG/TIF), Videos (MP4/AVI/MOV), or CSV Telemetry",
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
                raw_bytes = uf.read()
                new_inputs.append(
                    MediaInput(
                        item_id=f"UPL-IMG-{idx:03d}",
                        filename=clean_name,
                        media_type="image",
                        source_tag="uploaded",
                        latitude=v_lat,
                        longitude=v_lon,
                        location_label=manual_location.strip() or clean_name,
                        image_bytes=raw_bytes,
                    )
                )
            elif media_type == "video":
                raw_bytes = uf.read()
                suffix = Path(clean_name).suffix
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(raw_bytes)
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
                    csv_items = dataset_svc.csv_dataframe_to_media_inputs(df, clean_name, "uploaded")
                    new_inputs.extend(csv_items)
                    with st.expander(f"CSV Preview: {clean_name} ({len(df)} rows)"):
                        st.dataframe(df.head(20), width="stretch")
                except Exception as exc:
                    st.error(f"Failed to parse CSV `{clean_name}`: {exc}")

        if new_inputs:
            st.success(f"Validated {len(new_inputs)} input item(s) ready for Agentic AI assessment.")
            img_previews = [m for m in new_inputs if m.media_type == "image" and m.image_bytes]
            if img_previews:
                st.markdown("**Uploaded Image Previews**")
                cols = st.columns(min(3, len(img_previews)))
                for i, item in enumerate(img_previews[:6]):
                    with cols[i % len(cols)]:
                        st.image(item.image_bytes, caption=item.filename, width="stretch")

            if st.button("Run 5-Agent Assessment Pipeline", type="primary"):
                orchestrator = get_orchestrator(config)
                with st.spinner("Executing Image, Damage, Geospatial, Risk & Response Agents..."):
                    results = orchestrator.process_batch(
                        new_inputs, disaster_type=st.session_state["selected_disaster"]
                    )
                st.session_state["queued_inputs"] = new_inputs
                st.session_state["assessment_results"] = results
                st.success(f"Assessment complete for {len(results)} item(s).")
                st.rerun()


def page_ai_analysis(results: list[AssessmentPipelineResult]) -> None:
    st.subheader("Agentic AI Analysis & Object Detections")
    if not results:
        st.info("No assessed items available. Load demo data or upload disaster media first.")
        return

    labels = [f"{r.media.item_id} — {r.media.location_label} ({r.risk.priority.value})" for r in results]
    selected_idx = st.selectbox("Select Assessed Zone / Item", range(len(results)), format_func=lambda i: labels[i])
    res = results[selected_idx]

    st.markdown(
        f"**Status:** {priority_badge_html(res.risk.priority.value)} &nbsp; "
        f"**Damage Level:** `{res.damage.damage_level.value}` ({res.damage.damage_score}/100) &nbsp; "
        f"**Mode:** `{'SIMULATED / MOCK' if res.is_simulated else 'LIVE'}`",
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
        st.markdown("#### Agent 1: Image Interpretation")
        st.write(res.interpretation.summary)
        st.markdown("#### Agent 2: Damage Assessment")
        st.write(res.damage.explanation)
        for ind in res.damage.indicators:
            st.markdown(f"- {ind}")
        st.caption(f"**Confidence Limitations:** {res.damage.confidence_limitations}")

        st.markdown("#### Agent 4: Risk Prioritisation")
        st.write(res.risk.rationale)

    st.markdown("#### 5-Agent Execution Trace")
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
    st.subheader("Geospatial Analysis, OSRM Routing & NavIC GNSS Positioning")
    if not results:
        st.info("No assessed items available. Load FloodNet + Chennai data or upload geolocated media/CSV.")
    else:
        no_gps = [r for r in results if not r.geospatial.has_coordinates]
        if no_gps:
            st.warning(
                f"{len(no_gps)} record(s) have no GPS coordinates and are excluded from map pins "
                "(RESQ-AI never invents coordinates)."
            )

        fmap = build_disaster_folium_map(results, orchestrator.geo_service.facilities_gdf)
        components.html(fmap.get_root().render(), height=480)

        st.markdown("#### Accessibility, Weather & Nearest Chennai OSM Facilities")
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
        "Parses NMEA `$GIGGA`/`$GNGGA`/`$GNRMC` and GPX tracks. Live NavIC hardware integration "
        "requires a compatible NavIC L5/S-band receiver; sample NMEA tracks are clearly marked."
    )
    gnss_svc = GNSSService()
    col_g1, col_g2 = st.columns([1.2, 1.0])
    with col_g1:
        gnss_file = st.file_uploader("Upload NMEA (.nmea/.txt) or GPX (.gpx) Track", type=["nmea", "txt", "gpx"])
        use_sample_nmea = st.checkbox("Load Sample NavIC/Multi-GNSS UAV NMEA Track", value=True)
    with col_g2:
        gt_lat = st.number_input("Ground Truth Latitude (optional, for 10m check)", value=12.975200, format="%.6f")
        gt_lon = st.number_input("Ground Truth Longitude (optional, for 10m check)", value=80.221500, format="%.6f")

    points = []
    if gnss_file is not None:
        raw_txt = gnss_file.read().decode("utf-8", errors="ignore")
        if gnss_file.name.lower().endswith(".gpx"):
            points = gnss_svc.parse_gpx(raw_txt, is_hardware_verified=False)
        else:
            points = gnss_svc.parse_nmea(raw_txt, is_hardware_verified=False)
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
        st.caption(
            f"First Fix vs Reference Point Error: **{eval_res['mean_error_m']} m** "
            f"(Target <= 10.0 m: **{'PASS' if eval_res['meets_10m_target'] else 'EXCEEDS TARGET'}**)"
        )


def page_response_and_reports(results: list[AssessmentPipelineResult]) -> None:
    st.subheader("Emergency Response Recommendations & Exports")
    if not results:
        st.info("Run an assessment first to generate response plans and downloadable exports.")
        return

    st.markdown(
        f'<div class="disclaimer-box"><strong>DECISION SUPPORT NOTICE:</strong> '
        f"{results[0].response.decision_support_disclaimer}</div>",
        unsafe_allow_html=True,
    )

    for res in results:
        with st.expander(
            f"[{res.risk.priority.value} Priority] {res.media.location_label}",
            expanded=(res.risk.priority.value == "High"),
        ):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**Recommended Teams**")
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
            st.markdown(f"**Route Guidance:** {res.response.route_guidance}")
            st.markdown("**Action Plan:**")
            for a in res.response.action_plan:
                st.markdown(f"- {a}")

    st.divider()
    st.markdown("### Export Assessment Data & Reports")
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
        )
    with d2:
        st.download_button(
            f"Download GeoJSON ({geo_cnt} mapped)",
            data=geojson_bytes,
            file_name="resq_ai_assessments.geojson",
            mime="application/geo+json",
            width="stretch",
        )
        if skipped_cnt > 0:
            st.caption(f"{skipped_cnt} unmapped item(s) omitted from GeoJSON.")
    with d3:
        st.download_button(
            "Download Assessment Report (MD)",
            data=report_md.encode("utf-8"),
            file_name="resq_ai_disaster_report.md",
            mime="text/markdown",
            width="stretch",
        )


def page_history(results: list[AssessmentPipelineResult]) -> None:
    st.subheader("Detection History & Zone Summary")
    if not results:
        st.info("No detection history recorded in this session yet.")
        return

    st.markdown("#### Zone Assessment Summary")
    zone_df = results_to_zone_summary_dataframe(results)
    st.dataframe(zone_df, width="stretch", hide_index=True)

    st.markdown("#### Granular Object Detection Records")
    det_df = results_to_detections_dataframe(results)
    if not det_df.empty:
        st.dataframe(det_df, width="stretch", hide_index=True)
    else:
        st.caption("No granular bounding-box detections in current batch.")


def main() -> None:
    config = AppConfig.from_env()
    orchestrator = get_orchestrator(config)
    init_session_state()
    inject_eoc_styles()
    render_header(config, orchestrator)
    page = render_sidebar(config, orchestrator)
    results: list[AssessmentPipelineResult] = st.session_state["assessment_results"]

    if page == "Dashboard Overview":
        page_overview(results, orchestrator)
    elif page == "Disaster Data Input":
        page_data_input(config, orchestrator)
    elif page == "AI Agent Analysis":
        page_ai_analysis(results)
    elif page == "Geospatial & Accessibility Map":
        page_geospatial(results, orchestrator)
    elif page == "Emergency Response & Reports":
        page_response_and_reports(results)
    elif page == "Detection History":
        page_history(results)


if __name__ == "__main__":
    main()
