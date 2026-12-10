"""Dashboard controls and preview for the independent live worker."""

import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic

import pandas as pd
import streamlit as st

from src.boundary import Boundary
from src.classes import HUMAN, LIVESTOCK, WILD
from src.config import apply_model_profile, model_profiles, resolve
from src.live import ALERT_TYPES, EXIT, FENCE_ALERTS, PERSON_EXIT, PERSON_IN_FENCE, LiveSession, validate_alert_rules
from src.live_capture import VideoSource
from src.live_detector import DETAIL_SCANS
from src.live_profiles import PRESETS, apply_preset
from src.reference import reference_image
from app.fence_editor import edit_fence


class LiveControl:
    def __init__(self):
        self.lock = Lock()
        self.session = None


@st.cache_resource
def get_control():
    return LiveControl()


def start_feed(control, source, cfg, cleanup=None):
    # Cached controllers may survive a module reload. Use the current worker class.
    with control.lock:
        if control.session and control.session.running():
            raise ValueError("Stop the current feed before starting another.")
        session = LiveSession(source, cfg, cleanup=cleanup)
        session.start()
        control.session = session


FEED_STATES = {
    "STARTING": "Starting", "CONNECTING": "Connecting", "LIVE": "Live",
    "REPLAYING": "Replaying", "ENDED": "Replay complete", "STOPPED": "Stopped",
    "RECONNECTING": "Reconnecting", "STALE": "Waiting for frames", "ERROR": "Unavailable",
}

ALERT_LABELS = {
    "WILDLIFE": "Wildlife in zone",
    "WILDLIFE + PERSON": "Wildlife + person",
    "PERSON": "Person in zone",
    "LIVESTOCK": "Livestock in zone",
    "CAMERA OFFLINE": "Camera offline",
    "DEGRADED VIEW": "Poor visibility",
    EXIT: "Animal exit",
    PERSON_IN_FENCE: "Person in fence",
    PERSON_EXIT: "Person exit",
}
FENCE_MODES = {"off": "Off", "watch_zone": "Use watch zone", "polygon": "Custom fence"}
FENCE_GROUPS = {HUMAN: "People", LIVESTOCK: "Livestock", WILD: "Wildlife"}

CAMERA_ERRORS = {
    "webcam_open_failed": "The selected webcam could not be opened. Check the camera index and the permissions "
                          "for the app running Streamlit, and close other apps using the camera.",
    "webcam_no_frame": "The selected webcam opened but returned no image. Close other apps using it and try again.",
    "webcam_timeout": "The selected webcam did not return a frame in time. Check permissions and try again.",
}


def show_feed(was_running):
    session = get_control().session
    if session is None:
        with st.container(key="feed_placeholder"):
            st.markdown(":material/videocam_off:")
            st.subheader("Camera is idle")
            st.write("Choose a source and select Start feed, or draw a fence on a reference frame.")
        return

    snapshot = session.snapshot()
    if was_running and not snapshot["running"]:
        st.rerun()
    last = snapshot["last_result"]
    state = FEED_STATES[snapshot["state"]]
    status, source = st.columns([1, 2])
    status.markdown(f"**{state}**")
    source.caption(snapshot["source"])
    if snapshot["state"] == "ERROR":
        error = snapshot.get("error", "")
        if error in CAMERA_ERRORS:
            st.error(CAMERA_ERRORS[error])
        elif error.startswith("detector:"):
            st.error("The detection model could not start. Check that its weights and runtime are installed.")
            st.caption(f"Model startup reported {error.split(':', 1)[1]}.")
        else:
            st.error("The worker could not start or read this feed. Check your source and permissions.")
    elif snapshot["state"] in {"RECONNECTING", "STALE"}:
        message = ("Waiting for fresh frames. The displayed image is the last available preview."
                   if last.get("jpeg") else "Waiting for the camera to deliver its first frame.")
        st.warning(message)
    if fence_alert := next((row for row in snapshot["alerts"] if row["status"] in FENCE_ALERTS), None):
        banner = st.warning if fence_alert["status"] == PERSON_IN_FENCE else st.error
        banner(fence_alert["reason"], icon=":material/warning:")
    if last.get("jpeg"):
        with st.container(key="video_preview"):
            st.image(last["jpeg"], use_container_width=True)
        timestamp = last.get("preview_source_seconds", last.get("source_seconds"))
        if timestamp is not None:
            st.caption(f"Recording position {timestamp:.1f} s")
        st.markdown(
            '<div class="monitor-legend">'
            '<span><i style="--swatch:#ffbe4e"></i>Livestock</span>'
            '<span><i style="--swatch:#f17869"></i>Wildlife</span>'
            '<span><i style="--swatch:#68c872"></i>Person</span>'
            '<span><i style="--swatch:#69cce9"></i>Watch zone</span>'
            '<span><i style="--swatch:#91f2b2"></i>Exit fence</span>'
            '<span><i style="--swatch:#c3a0f8"></i>Detail or review</span>'
            '</div>',
            unsafe_allow_html=True,
        )
    elif startup_preview := snapshot.get("startup_preview"):
        with st.container(key="video_preview"):
            st.image(startup_preview, use_container_width=True)
        st.caption("First camera frame · loading detection model" if snapshot["running"]
                   else "First camera frame · detection unavailable")
    elif snapshot["running"] and snapshot["state"] == "CONNECTING":
        st.info("Connecting to the camera and waiting for its first frame.")
    elif snapshot["running"] and snapshot["state"] not in {"RECONNECTING", "STALE"}:
        st.info("Preparing the model and connecting to the video source.")

    if last:
        st.write(last["reason"])
        if last.get("explanation") and st.checkbox("Inspect the latest decision", key="inspect_live_decision"):
            st.json(last["explanation"], expanded=1)
        if last["degraded"]:
            st.warning("The watch zone is very dark or has little visible contrast.")
        if (snapshot.get("last_review") is None and session.settings.get("night_review_weights")
                and session.settings.get("night_review_mode") != "off"):
            st.caption("Night animal review is enabled. Possible animals appear here when a review finds them.")
    # A code reload can leave an older LiveSession in Streamlit's resource cache.
    if getattr(session, "boundary", None) is not None:
        counts = last.get("boundary_counts") or {}
        if (people := counts.get("people_inside")) is not None:
            st.caption(f"{people} {'person' if people == 1 else 'people'} inside the mint fence")
        st.caption(f'{counts.get("inside", 0)} inside · {counts.get("edge", 0)} near the boundary · '
                   f'{counts.get("outside", 0)} outside the mint boundary')
    if guide := snapshot.get("boundary_guide"):
        with st.expander("Boundary edge guide"):
            st.image(guide, caption="Numbered vertices and strong image edges on the first frame")
    review = snapshot.get("last_review")
    if review and (not snapshot["running"] or monotonic() - review["received"] <= 4):
        position = f" at {review['source_seconds']:.1f} s" if review["source_seconds"] is not None else ""
        st.info(f"Night review found {review['count']} possible animal(s){position}. Species unconfirmed.")
    counts = last.get("preview_counts") or {}
    resources = snapshot.get("resource_use") or {}
    livestock, alerts, cpu, ram = st.columns(4)
    livestock.metric("Livestock in view", counts.get("livestock", 0), help="Detections in the displayed frame at the alert score.")
    alerts.metric("Session alerts", snapshot["alert_count"])
    cpu.metric("Process CPU", f'{resources["process_cpu_pct"]:.0f}%' if resources else "—",
               help="100% represents one CPU core. Includes the local dashboard process.")
    ram.metric("Process RAM", f'{resources["rss_mib"]} MiB' if resources else "—",
               help="Resident memory for the local dashboard and detection worker together.")
    with st.expander("Feed diagnostics"):
        st.caption(f'{snapshot["captured"]} read · {snapshot["analyzed"]} analyzed · '
                   f'{snapshot["skipped"]} skipped · {snapshot["read_interruptions"]} interruptions')
        if last:
            st.caption(f'{last["frame_to_result_ms"]} ms frame to result · {last["crop_passes"]} detail passes · '
                       f'{last.get("review_passes", 0)} night checks')
            if (brightness := last.get("brightness")) is not None:
                st.caption(f'Watch-zone brightness {brightness:.0f}/255 · contrast {last["contrast"]:.0f}')
        if snapshot["recent_analyzed_fps"] is not None:
            st.caption(f'{snapshot["recent_analyzed_fps"]} analyzed frames/s over recent samples')
        if delivery := snapshot.get("external_alerts"):
            st.caption(f'External delivery: {delivery["delivered"]} delivered · {delivery["failed"]} failed · '
                       f'{delivery["dropped"]} dropped · {delivery["queued"]} queued')
    st.subheader("Recent alerts")
    if not snapshot["alerts"]:
        st.caption("No alerts in this session.")
        return
    table = pd.DataFrame(snapshot["alerts"]).reindex(columns=[
        "timestamp_utc", "source_seconds", "status", "track_id", "reason", "frame_to_alert_ms",
    ]).rename(columns={"timestamp_utc": "Time (UTC)", "source_seconds": "Replay position (s)",
                       "status": "Alert", "track_id": "Track", "reason": "Details",
                       "frame_to_alert_ms": "Processing (ms)"})
    table["Alert"] = table["Alert"].map(lambda code: ALERT_LABELS.get(code, code))
    for column in ("Track", "Replay position (s)", "Processing (ms)"):
        table[column] = pd.to_numeric(table[column], errors="coerce")
    table["Track"] = table["Track"].astype("Int64")
    st.dataframe(table, hide_index=True, column_order=["Alert", "Details", "Track", "Replay position (s)",
                                                       "Time (UTC)", "Processing (ms)"])
    evidence = next((row["evidence"] for row in snapshot["alerts"] if row["evidence"]), "")
    if evidence and Path(evidence).is_file():
        with st.expander("Latest event evidence"):
            st.image(evidence)
    if snapshot["alerts"][0].get("explanation") and st.checkbox("Inspect the latest alert",
                                                               key="inspect_live_alert"):
        st.json(snapshot["alerts"][0]["explanation"], expanded=1)
    log = session.output / "alerts.csv"
    st.caption(f"Full CSV saved to {log}")
    recent_log = pd.DataFrame(list(reversed(snapshot["alerts"]))).drop(
        columns=["explanation"], errors="ignore"
    ).to_csv(index=False)
    st.download_button("Download recent alerts", recent_log, file_name="live-recent-alerts.csv", mime="text/csv")


def setup_detail(settings, running):
    default_area = settings.get("detail_zone")
    mode = st.selectbox("Detail area", ["Off", "Follow watch zone", "Lower third", "Custom"],
                        index=3 if default_area else int(settings["crop_mode"] != "off"), disabled=running)
    settings.pop("detail_zone", None)
    if mode == "Off":
        settings["crop_mode"] = "off"
        return True
    scan = st.selectbox("Detail layout", list(DETAIL_SCANS),
                        index=list(DETAIL_SCANS).index(settings.get("detail_scan", "legacy")),
                        format_func=DETAIL_SCANS.get, disabled=running)
    settings["detail_scan"] = scan
    if mode == "Follow watch zone":
        settings["crop_mode"] = st.selectbox("Detail scan", ["adaptive", "fixed"], format_func=str.capitalize,
                                              index=int(settings["crop_mode"] == "fixed"), disabled=running)
        return True
    bounds = default_area or {"left": 0, "top": 0.67, "right": 1, "bottom": 0.96}
    if mode == "Custom":
        left, right = st.slider("Detail width (%)", 0, 100, (round(100 * bounds["left"]),
                                                           round(100 * bounds["right"])), disabled=running)
        top, bottom = st.slider("Detail height (%)", 0, 100, (round(100 * bounds["top"]),
                                                             round(100 * bounds["bottom"])), disabled=running)
        if left == right or top == bottom:
            st.error("The detail area needs a positive width and height.")
            return False
        bounds = {"left": left / 100, "right": right / 100, "top": top / 100, "bottom": bottom / 100}
    settings.update(detail_zone=bounds, crop_mode="fixed")
    st.caption("The violet outline marks the area given extra analysis. The blue zone still controls alerts.")
    if scan == "legacy":
        settings["detail_tiles"] = 2 if st.checkbox("Alternate overlapping detail tiles", value=True,
                                                    disabled=running) else 1
    return True


def setup_boundary(cfg, running, kind):
    settings = cfg["live"]
    configured = settings.get("boundary_mode", "off")
    mode = st.radio("Exit fence", list(FENCE_MODES), index=list(FENCE_MODES).index(configured),
                    format_func=FENCE_MODES.get, key="live_fence_mode", disabled=running)
    settings["boundary_mode"] = mode
    if mode == "off":
        st.caption("Turn on a fence to track people or animals against its outline.")
        return True, False
    if mode == "watch_zone":
        st.caption("The blue rectangle in the sidebar is used as the exit fence.")
    settings["boundary_groups"] = st.multiselect(
        "Track inside the fence", list(FENCE_GROUPS),
        default=settings.get("boundary_groups", [HUMAN, LIVESTOCK] if kind == "Webcam" else [LIVESTOCK]),
        format_func=FENCE_GROUPS.get, disabled=running,
    )
    if HUMAN in settings["boundary_groups"]:
        st.caption("People can trigger alerts when confirmed inside and when they cross out.")
    valid_groups = bool(settings["boundary_groups"])
    if not valid_groups:
        st.error("Choose at least one group to track.")
    drawing = False
    with st.expander("Fence options"):
        if HUMAN in settings["boundary_groups"]:
            anchor_labels = {"center": "Body center", "feet": "Feet"}
            settings["person_boundary_anchor"] = st.selectbox(
                "Person position", list(anchor_labels),
                index=int(settings.get("person_boundary_anchor") == "feet"),
                format_func=anchor_labels.get, disabled=running,
                help="Use Body center for close-up views. Use Feet for a ground boundary when the feet are visible.",
            )
        settings["boundary_arming"] = st.selectbox(
            "Exit confirmation", ["strict", "adaptive"], format_func=str.capitalize,
            index=int(settings.get("boundary_arming") == "adaptive"), disabled=running,
            help="Adaptive can confirm a late crossing when a high-confidence track moves across the edge.",
        )
        settings["boundary_edge_guide"] = st.checkbox(
            "Show first-frame edge guide", value=settings.get("boundary_edge_guide", True), disabled=running,
        )
        if mode == "polygon":
            method = st.radio("Fence input", ["Draw on image", "Enter coordinates"],
                              key="live_fence_input", disabled=running)
            drawing = method == "Draw on image"
            if not drawing:
                configured_points = settings.get("boundary_points", ())
                values = "\n".join(f"{x * 100:g},{y * 100:g}" for x, y in configured_points)
                entered = st.text_area("Boundary vertices (x,y % per line)", value=values,
                                       placeholder="10,40\n90,40\n90,90\n10,90", disabled=running)
                try:
                    settings["boundary_points"] = Boundary.from_percent_text(entered).points
                except ValueError as exc:
                    st.error(str(exc))
                    return False, drawing
    return valid_groups, drawing


def setup_alerts(settings, running):
    options = [status for status in ALERT_TYPES if status not in FENCE_ALERTS]
    try:
        defaults = validate_alert_rules(settings)
    except ValueError as exc:
        st.error(str(exc))
        return False

    settings["alert_statuses"] = st.multiselect(
        "Watch-zone and camera alerts", options, default=[status for status in defaults if status in options],
        format_func=ALERT_LABELS.get, disabled=running,
    )
    if settings["boundary_mode"] != "off":
        groups = settings["boundary_groups"]
        if HUMAN in groups:
            settings["alert_statuses"].extend((PERSON_IN_FENCE, PERSON_EXIT))
        if LIVESTOCK in groups or WILD in groups:
            settings["alert_statuses"].append(EXIT)
    return True


def setup_processing(cfg, profile, running):
    settings = cfg["live"]
    with st.expander("Detection and overlay"):
        chosen_model = st.selectbox("Detector model", ["Configured", *model_profiles(cfg)], disabled=running)
        valid_model = True
        if chosen_model != "Configured":
            try:
                apply_model_profile(cfg, chosen_model)
            except ValueError as exc:
                valid_model = False
                st.error(str(exc))
        settings["sample_fps"] = st.slider("Analysis frames per second", 1, 10, settings["sample_fps"],
                                           key=f"analysis_rate_{profile}", disabled=running)
        settings["overlay"] = st.radio("Animal overlay", ["markers", "boxes"], format_func=str.capitalize,
                                       horizontal=True, disabled=running)
        if st.checkbox("Higher preview refresh", disabled=running,
                       help="Refresh up to five times per second. The analysis rate stays the same."):
            settings["preview_fps"] = min(5, settings["sample_fps"])
        valid_detail = setup_detail(settings, running)
        st.caption(f"Model {Path(cfg['detector']['weights']).name}")
    return valid_model and valid_detail


def setup_night(cfg, running):
    settings = cfg["live"]
    weights = settings.get("night_review_weights")
    modes = {"Off": "off", "Auto (dark view)": "auto", "Infrared camera": "infrared"}
    default = settings.get("night_review_mode", "auto") if weights else "off"
    with st.expander("Night vision"):
        selected = st.selectbox("Night animal review", list(modes), index=list(modes.values()).index(default),
                                disabled=running, help="Marks possible animals for review in dark or infrared footage.")
        settings["night_review_mode"] = modes[selected]
        if selected == "Off":
            return True
        path = st.text_input("Night review model (.pt or .onnx)", value=weights or "", disabled=running)
        weight_path = resolve(cfg, Path(path.strip()).expanduser())
        if weight_path.suffix.lower() not in {".pt", ".onnx"} or not weight_path.is_file():
            st.error("Select an installed MegaDetector checkpoint to enable night review.")
            return False
        settings["night_review_weights"] = str(weight_path)
    return True


def select_draw_fence():
    st.session_state["live_fence_mode"] = "polygon"
    st.session_state["live_fence_input"] = "Draw on image"
    st.session_state["live_show_fence"] = True


def render_live(cfg, valid_zone):
    control = get_control()
    running = bool(control.session and control.session.running())
    settings = cfg["live"]
    with st.container(key="feed_setup", border=True):
        st.subheader("Camera source")
        source_col, address_col, profile_col = st.columns([1.1, 2.1, 1])
        demo = os.getenv("WATCH_ZONE_DEMO_VIDEO")
        kind = source_col.selectbox("Video source", ["Webcam", "CCTV (RTSP)", "Replay recording"],
                                    index=2 if demo else 0, disabled=running)
        recording = local_path = url = None
        index = 0
        with address_col:
            if kind == "Webcam":
                index = st.number_input("Local webcam index", min_value=0, max_value=32, step=1, disabled=running)
                st.caption("Uses the camera attached to the computer running Streamlit.")
            elif kind == "CCTV (RTSP)":
                url = st.text_input("Authorized RTSP URL", type="password", disabled=running)
            else:
                method = st.radio("Recording input", ["Upload", "Local path"], index=1 if demo else 0,
                                  horizontal=True, disabled=running)
                if method == "Upload":
                    recording = st.file_uploader("Choose a recording", type=["mp4", "mov", "avi", "webm"],
                                                 disabled=running)
                else:
                    local_path = st.text_input("Recording path on this computer", value=demo or "",
                                               disabled=running)
        profile = profile_col.selectbox("Performance profile", list(PRESETS), disabled=running)
        apply_preset(cfg, profile)
        actions = st.container(key="feed_actions")

    source_ready = kind == "Webcam" or bool(url or local_path or recording)
    source_identity = (kind, index, url, local_path, getattr(recording, "file_id", None))
    source_key = sha256(repr(source_identity).encode("utf-8")).hexdigest()

    def load_source(folder=None):
        if kind == "Webcam":
            return VideoSource.webcam(index)
        if kind == "CCTV (RTSP)":
            return VideoSource.rtsp(url)
        if local_path:
            return VideoSource.replay(Path(local_path).expanduser())
        path = folder / Path(recording.name).name
        path.write_bytes(recording.getbuffer())
        return VideoSource.replay(path)

    def load_reference():
        if recording:
            with TemporaryDirectory(prefix="watch-zone-fence-") as folder:
                return reference_image(load_source(Path(folder)), settings["timeout_ms"])
        return reference_image(load_source(), settings["timeout_ms"])

    display, tools = st.columns([2.65, 1.15], gap="medium")
    with tools, st.container(key="monitor_tools", border=True):
        st.subheader("Fence & alerts")
        valid_boundary, drawing = setup_boundary(cfg, running, kind)
        valid_alerts = setup_alerts(settings, running)
        st.divider()
        valid_processing = setup_processing(cfg, profile, running)
        valid_night = setup_night(cfg, running)
        st.caption(f"{settings['sample_fps']} analysis frames/s · {settings['preview_width']} px preview")

    saved_fence = st.session_state.get("fence_draft") or {}
    saved_boundary = saved_fence.get("boundary") if saved_fence.get("source") == source_key else None
    editing = drawing and not running and (st.session_state.get("live_show_fence", True) or saved_boundary is None)
    if drawing and not running and saved_boundary is not None:
        settings["boundary_points"] = saved_boundary.points
    with display, st.container(key="monitor_feed", border=True):
        if editing:
            st.subheader("Draw virtual fence")
            st.caption("This is a still frame for drawing. Keep both sides of the fence visible, then start the feed.")
            try:
                boundary = edit_fence(settings.get("boundary_points"), source_key, load_reference, source_ready)
            except ValueError as exc:
                st.error(str(exc))
                boundary = None
            if boundary is None:
                valid_boundary = False
            else:
                settings["boundary_points"] = boundary.points
        else:
            heading, action = st.columns([2, 1], vertical_alignment="center")
            heading.subheader("Camera preview")
            action.button("Draw fence", on_click=select_draw_fence, disabled=running, use_container_width=True)
            if running:
                st.caption("Stop the feed to edit its fence or change the source.")
            preview_rate = control.session.settings.get("preview_fps", 2) if running else None
            st.fragment(show_feed, run_every=1 / preview_rate if preview_rate else None)(running)

    with actions:
        start, stop, status = st.columns([1, 0.85, 3], vertical_alignment="center")
        ready = valid_zone and valid_boundary and valid_alerts and valid_processing and valid_night and source_ready
        if start.button("Start feed", type="primary", disabled=running or not ready, use_container_width=True):
            folder = None
            try:
                if recording:
                    folder = TemporaryDirectory(prefix="watch-zone-replay-")
                source = load_source(Path(folder.name) if folder is not None else None)
                start_feed(control, source, cfg, cleanup=folder.cleanup if folder is not None else None)
            except (ValueError, OSError) as exc:
                if folder is not None:
                    folder.cleanup()
                status.error(str(exc))
            else:
                st.session_state["live_show_fence"] = False
                st.rerun()
        if stop.button("Stop feed", disabled=not running, use_container_width=True):
            control.session.stop()
            st.rerun()
        if not running:
            if not source_ready:
                status.caption("Choose a recording or enter the camera URL.")
            elif editing and not valid_boundary:
                status.caption("Load a frame and save your fence before starting.")
            elif not ready:
                status.caption("Check the highlighted settings before starting.")
