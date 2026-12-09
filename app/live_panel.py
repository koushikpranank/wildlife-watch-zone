"""Dashboard controls and preview for the independent live worker."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic

import pandas as pd
import streamlit as st

from src.boundary import Boundary
from src.classes import LIVESTOCK, WILD
from src.live import ALERT_TYPES, EXIT, LiveSession
from src.live_capture import VideoSource
from src.live_profiles import PRESETS, apply_preset


class LiveControl:
    def __init__(self):
        self.lock = Lock()
        self.session = None

    def start(self, source, cfg, cleanup=None):
        with self.lock:
            if self.session and self.session.running():
                raise ValueError("Stop the current feed before starting another.")
            self.session = LiveSession(source, cfg, cleanup=cleanup)
            self.session.start()


@st.cache_resource
def get_control():
    return LiveControl()


FEED_STATES = {
    "STARTING": "Starting", "CONNECTING": "Connecting", "LIVE": "Live",
    "REPLAYING": "Replaying", "ENDED": "Replay complete", "STOPPED": "Stopped",
    "RECONNECTING": "Reconnecting", "STALE": "Waiting for frames", "ERROR": "Unavailable",
}


def show_feed(was_running):
    session = get_control().session
    if session is None:
        with st.container(key="feed_placeholder"):
            st.markdown(":material/videocam_off:")
            st.subheader("No feed selected")
            st.write("Choose a webcam, CCTV stream, or recording to begin.")
        return

    snapshot = session.snapshot()
    if was_running and not snapshot["running"]:
        st.rerun()
    last = snapshot["last_result"]
    state = FEED_STATES[snapshot["state"]]
    st.markdown(f"**{state}**")
    st.caption(snapshot["source"])
    if snapshot["state"] == "ERROR":
        st.error("The worker could not start or read this feed. Check your source, model weights, and permissions.")
    elif snapshot["state"] in {"RECONNECTING", "STALE"}:
        st.warning("Waiting for fresh frames. The displayed image is the last available preview.")
    if latest_exit := next((row for row in snapshot["alerts"] if row["status"] == EXIT), None):
        st.error(latest_exit["reason"], icon=":material/warning:")
    if last.get("jpeg"):
        with st.container(key="video_preview"):
            st.image(last["jpeg"], use_container_width=True)
        timestamp = last.get("preview_source_seconds")
        if timestamp is not None:
            st.caption(f"Recording position {timestamp:.1f} s")
        if session.settings.get("overlay") == "markers":
            st.caption("Amber livestock · Red wildlife · Green person · Blue watch zone · Violet detail or review")
    elif snapshot["running"]:
        st.info("Preparing the model and connecting to the video source.")

    if last:
        st.write(last["reason"])
        if last["degraded"]:
            st.warning("The watch zone is very dark or has little visible contrast.")
    if session.boundary:
        counts = last.get("boundary_counts") or {}
        st.caption(f'{counts.get("inside", 0)} inside · {counts.get("edge", 0)} near the boundary · '
                   f'{counts.get("outside", 0)} outside the mint boundary')
    if guide := snapshot["boundary_guide"]:
        with st.expander("Boundary edge guide"):
            st.image(guide, caption="Numbered vertices and strong image edges on the first frame")
    review = snapshot["last_review"]
    if review and (not snapshot["running"] or monotonic() - review["received"] <= 4):
        position = f" at {review['source_seconds']:.1f} s" if review["source_seconds"] is not None else ""
        st.info(f"Night review found {review['count']} possible animal(s){position}. Species unconfirmed.")
    counts = last.get("preview_counts") or {}
    resources = snapshot["resource_use"]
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
                       f'{last["review_passes"]} night checks')
        if snapshot["recent_analyzed_fps"] is not None:
            st.caption(f'{snapshot["recent_analyzed_fps"]} analyzed frames/s over recent samples')
    st.subheader("Recent alerts")
    if not snapshot["alerts"]:
        st.caption("No alerts in this session.")
        return
    st.dataframe(pd.DataFrame(snapshot["alerts"])[[
        "timestamp_utc", "source_seconds", "status", "track_id", "reason", "frame_to_alert_ms",
    ]], hide_index=True)
    evidence = next((row["evidence"] for row in snapshot["alerts"] if row["evidence"]), "")
    if evidence:
        with st.expander("Latest event evidence"):
            st.image(evidence)
    log = session.output / "alerts.csv"
    st.caption(f"Full CSV saved to {log}")
    recent_log = pd.DataFrame(list(reversed(snapshot["alerts"]))).to_csv(index=False)
    st.download_button("Download recent alerts", recent_log, file_name="live-recent-alerts.csv", mime="text/csv")


def setup_detail(settings, running):
    default_area = settings.get("detail_zone")
    mode = st.selectbox("Detail area", ["Off", "Follow watch zone", "Lower third", "Custom"],
                        index=3 if default_area else int(settings["crop_mode"] != "off"), disabled=running)
    settings.pop("detail_zone", None)
    if mode == "Off":
        settings["crop_mode"] = "off"
        return True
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
    settings["detail_tiles"] = 2 if st.checkbox("Alternate overlapping detail tiles", value=True,
                                                disabled=running) else 1
    return True


def setup_boundary(cfg, running):
    settings = cfg["live"]
    modes = {"Off": "off", "Blue watch zone": "watch_zone", "Custom polygon": "polygon"}
    configured = settings.get("boundary_mode", "off")
    with st.expander("Animal exit alerts", expanded=configured != "off"):
        selected = st.selectbox("Exit boundary", list(modes), index=list(modes.values()).index(configured),
                                disabled=running)
        settings["boundary_mode"] = modes[selected]
        if selected == "Off":
            return True
        st.caption("Keep both sides visible. An alert requires the same tracked animal on both sides.")
        if selected == "Custom polygon":
            default = settings.get("boundary_points", [(0.08, 0.68), (0.94, 0.68), (0.94, 0.94), (0.08, 0.94)])
            vertices = st.text_area("Boundary vertices (x,y % per line)",
                                    value="\n".join(f"{x*100:g},{y*100:g}" for x, y in default),
                                    disabled=running, help="Start at one corner and enter each point around the area.")
            try:
                settings["boundary_points"] = Boundary.from_percent_text(vertices).points
            except ValueError as exc:
                st.error(str(exc))
                return False
        settings["boundary_groups"] = st.multiselect(
            "Track exits for", [LIVESTOCK, WILD], default=settings.get("boundary_groups", [LIVESTOCK]),
            format_func=lambda group: "Livestock" if group == LIVESTOCK else "Wildlife", disabled=running,
        )
        settings["boundary_edge_guide"] = st.checkbox("Show first-frame edge guide", value=True, disabled=running)
        if not settings["boundary_groups"]:
            st.error("Choose at least one group to track.")
            return False
        return True


def render_live(cfg, valid_zone):
    control = get_control()
    running = bool(control.session and control.session.running())
    display, setup = st.columns([2.55, 1], gap="large")
    with setup, st.container(key="feed_setup", border=True):
        st.subheader("Feed setup")
        demo = os.getenv("WATCH_ZONE_DEMO_VIDEO")
        kind = st.selectbox("Video source", ["Webcam", "CCTV (RTSP)", "Replay recording"],
                            index=2 if demo else 0, disabled=running)
        recording = local_path = url = None
        index = 0
        if kind == "Webcam":
            index = st.number_input("Local webcam index", min_value=0, max_value=32, step=1, disabled=running)
        elif kind == "CCTV (RTSP)":
            url = st.text_input("Authorized RTSP URL", type="password", disabled=running)
        else:
            method = st.radio("Recording input", ["Upload", "Local path"], index=1 if demo else 0,
                              horizontal=True, disabled=running)
            if method == "Upload":
                recording = st.file_uploader("Choose a recording", type=["mp4", "mov", "avi", "webm"],
                                             disabled=running)
            else:
                local_path = st.text_input("Recording path on this computer", value=demo or "", disabled=running)
        name = st.selectbox("Performance profile", list(PRESETS), disabled=running)
        apply_preset(cfg, name)
        settings = cfg["live"]
        st.caption(f"{settings['sample_fps']} analysis frames/s · {settings['preview_width']} px preview")
        valid_detail = setup_detail(settings, running)
        valid_boundary = setup_boundary(cfg, running)
        weights = settings.get("night_review_weights")
        with st.expander("Overlay and alerts"):
            settings["sample_fps"] = st.slider("Analysis rate (frames/s)", 1, 10, settings["sample_fps"],
                                               key=f"analysis_rate_{name}", disabled=running)
            settings["overlay"] = st.radio("Overlay", ["markers", "boxes"], format_func=str.capitalize,
                                          horizontal=True, disabled=running)
            settings["alert_statuses"] = st.multiselect(
                "Other alerts", [status for status in ALERT_TYPES if status != EXIT],
                default=[status for status in settings["alert_statuses"] if status != EXIT], disabled=running,
            )
            if weights and not st.checkbox("Night animal review", value=True, disabled=running):
                settings.pop("night_review_weights", None)
            st.caption(f"Model {Path(cfg['detector']['weights']).name}")
        if valid_boundary and settings["boundary_mode"] != "off":
            settings["alert_statuses"] = [*settings["alert_statuses"], EXIT]
        start, stop = st.columns(2)
        ready = valid_zone and valid_detail and valid_boundary and (kind == "Webcam" or bool(url or local_path or recording))
        if start.button("Start feed", type="primary", disabled=running or not ready, use_container_width=True):
            folder = None
            try:
                if kind == "Webcam":
                    source = VideoSource.webcam(index)
                elif kind == "CCTV (RTSP)":
                    source = VideoSource.rtsp(url)
                elif local_path:
                    source = VideoSource.replay(Path(local_path).expanduser())
                else:
                    folder = TemporaryDirectory(prefix="watch-zone-replay-")
                    path = Path(folder.name) / Path(recording.name).name
                    path.write_bytes(recording.getbuffer())
                    source = VideoSource.replay(path)
                control.start(source, cfg, cleanup=folder.cleanup if folder is not None else None)
            except (ValueError, OSError) as exc:
                if folder is not None:
                    folder.cleanup()
                st.error(str(exc))
            else:
                st.rerun()
        if stop.button("Stop", disabled=not running, use_container_width=True):
            control.session.stop()
            st.rerun()

    with display, st.container(key="monitor_feed", border=True):
        st.fragment(show_feed, run_every=0.5 if running else None)(running)
