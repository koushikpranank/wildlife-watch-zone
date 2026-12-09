"""Streamlit controls and preview for the independent live worker."""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import pandas as pd
import streamlit as st

from src.live import ALERT_TYPES, LiveSession
from src.live_capture import VideoSource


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


def show_feed():
    session = get_control().session
    if session is None:
        return
    snapshot = session.snapshot()
    last = snapshot["last_result"]
    left, center, right = st.columns(3)
    left.metric("Feed status", snapshot["state"])
    center.metric("Frames analyzed", snapshot["analyzed"])
    right.metric("Alerts", snapshot["alert_count"])
    if snapshot["state"] == "ERROR":
        st.error("The worker could not run. Check the video source, model weights, and local permissions.")
    elif snapshot["state"] in {"RECONNECTING", "STALE"}:
        st.warning("Waiting for fresh frames. The preview below is the last analyzed frame.")
    if last.get("jpeg"):
        st.image(last["jpeg"])
        st.write(last["reason"])
        if last["degraded"]:
            st.warning("The watch zone is very dark or has little visible contrast.")
        timing = f'{last["frame_to_result_ms"]} ms from frame receipt to result'
        if last["source_seconds"] is not None:
            timing = f'{last["source_seconds"]:.1f}s into the recording · {timing}'
        st.caption(f'{timing} · {last["crop_passes"]} extra zone passes')
    with st.expander("Feed diagnostics"):
        st.write(f'{snapshot["captured"]} frames read · {snapshot["skipped"]} source frames skipped '
                 f'· {snapshot["read_interruptions"]} interruptions')
        if snapshot["capture_age_ms"] is not None:
            st.write(f'Current frame age {snapshot["capture_age_ms"]} ms')
        if snapshot["recent_analyzed_fps"] is not None:
            st.write(f'{snapshot["recent_analyzed_fps"]} analyzed frames/s over recent samples')
    if snapshot["alerts"]:
        st.subheader("Recent alerts")
        st.dataframe(pd.DataFrame(snapshot["alerts"])[[
            "timestamp_utc", "source_seconds", "status", "reason", "frame_to_alert_ms",
        ]], hide_index=True)
        evidence = next((row["evidence"] for row in snapshot["alerts"] if row["evidence"]), "")
        if evidence:
            with st.expander("Latest event evidence"):
                st.image(evidence)
        st.download_button("Download live alert CSV", (session.output / "alerts.csv").read_bytes(),
                           file_name="live-alerts.csv", mime="text/csv")


@st.fragment(run_every=0.5)
def render_live(cfg, valid_zone):
    control = get_control()
    running = bool(control.session and control.session.running())
    st.caption("Run one feed at a time. The worker uses the watch zone and thresholds selected at startup.")
    kind = st.radio("Source", ["Webcam", "CCTV (RTSP)", "Replay recording"], horizontal=True, disabled=running)
    recording = None
    if kind == "Webcam":
        index = st.number_input("Local webcam index", min_value=0, max_value=32, step=1, disabled=running)
    elif kind == "CCTV (RTSP)":
        url = st.text_input("Authorized RTSP URL", type="password", disabled=running)
        st.caption("Enter the stream URL from your CCTV camera or recorder.")
    else:
        recording = st.file_uploader("Recording to replay", type=["mp4", "mov", "avi", "webm"], disabled=running)
        st.caption("Replay follows the recording's frame rate.")
    with st.expander("Live alert and CPU settings"):
        settings = cfg["live"]
        settings["alert_statuses"] = st.multiselect(
            "Alert on", ALERT_TYPES, default=settings["alert_statuses"], disabled=running,
        )
        settings["crop_mode"] = st.selectbox(
            "Extra watch-zone processing", ["off", "fixed", "adaptive"],
            index=["off", "fixed", "adaptive"].index(settings["crop_mode"]), disabled=running,
        )
        settings["sample_fps"] = st.slider("Analysis frames per second", 1, 10,
                                           int(settings["sample_fps"]), disabled=running)
    start_column, stop_column = st.columns(2)
    ready = valid_zone and (kind == "Webcam" or (kind == "CCTV (RTSP)" and bool(url))
                            or (kind == "Replay recording" and recording is not None))
    if start_column.button("Start live analysis", type="primary", disabled=running or not ready):
        folder = None
        try:
            if kind == "Webcam":
                source = VideoSource.webcam(index)
            elif kind == "CCTV (RTSP)":
                source = VideoSource.rtsp(url)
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
    if stop_column.button("Stop live analysis", disabled=not running):
        control.session.stop()
        st.rerun()
    show_feed()
