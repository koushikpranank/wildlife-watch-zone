"""Local dashboard for reviewing wildlife activity in a virtual watch zone."""

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.annotate import draw_zone  # noqa: E402
from src.classes import LABELS  # noqa: E402
from src.config import load_config, resolve  # noqa: E402
from src.decision import WILDLIFE_STATUSES  # noqa: E402
from src.pipeline import process_image, process_video  # noqa: E402
from src.zone import WatchZone  # noqa: E402
from app.live_panel import render_live  # noqa: E402


def clear_result(key):
    st.session_state.pop(key, None)


def clear_analysis_results():
    clear_result("photo_result")
    clear_result("video_result")


def analyze_upload(upload, *, video=False, max_seconds=None, progress=None, detail=False, probe=False):
    with tempfile.TemporaryDirectory(prefix="wildlife-watch-") as tmp:
        folder = Path(tmp)
        source = folder / Path(upload.name).name
        source.write_bytes(upload.getbuffer())
        if video:
            result = process_video(source, cfg=cfg, out_dir=folder / "result",
                                   max_seconds=max_seconds, progress=progress, detail=detail)
        else:
            result = process_image(source, cfg=cfg, out_dir=folder / "result", detail=detail, probe=probe)
            if result["sensitivity_path"]:
                result["sensitivity_image"] = Path(result["sensitivity_path"]).read_bytes()
        output = Path(result["annotated_path"])
        result["media"] = output.read_bytes()
        result["filename"] = output.name
        return result


st.set_page_config(page_title="Wildlife Watch Zone", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""
<style>
    .stMainBlockContainer { max-width: 1510px; padding-top: 2.75rem; }
    .stMainBlockContainer h1 { font-size: clamp(1.8rem, 3.2vw, 2.7rem); letter-spacing: -.035em; }
    div[data-testid="stTabs"] button { min-height: 42px; font-weight: 600; }
    .st-key-feed_setup, .st-key-monitor_feed, .st-key-monitor_tools {
        background: #16221c; border-radius: 12px;
    }
    .st-key-feed_setup h3, .st-key-monitor_tools h3, .st-key-monitor_feed h3 {
        font-size: 1.14rem; letter-spacing: -.015em;
    }
    .st-key-feed_placeholder, .st-key-fence_placeholder {
        display: grid; place-content: center; text-align: center; min-height: 320px;
        background: #101a14; border: 1px dashed #446452; border-radius: 8px;
        padding: 1rem;
    }
    .st-key-feed_placeholder [data-testid="stMarkdownContainer"],
    .st-key-fence_placeholder [data-testid="stMarkdownContainer"] { color: #c5d8cb; }
    .st-key-feed_placeholder [data-testid="stIconMaterial"],
    .st-key-fence_placeholder [data-testid="stIconMaterial"] { color: #a7e8b9; font-size: 32px; }
    .st-key-feed_actions button, .st-key-monitor_feed button { min-height: 40px; }
    .st-key-feed_actions button[data-testid="stBaseButton-primary"]:not(:disabled),
    .st-key-monitor_feed button[data-testid="stBaseButton-primary"]:not(:disabled),
    .st-key-monitor_tools [data-baseweb="tag"] { color: #12291c; }
    .st-key-monitor_tools [data-baseweb="tag"] span[title] {
        color: #12291c; max-width: none;
    }
    .st-key-video_preview [data-testid="stImage"],
    .st-key-video_preview [data-testid="stImageContainer"] { width: 100% !important; }
    .st-key-video_preview [data-testid="stImage"] img {
        width: 100% !important; aspect-ratio: 16 / 9; object-fit: contain;
        background: #0d1510; border-radius: 8px;
    }
    .st-key-monitor_feed [data-testid="stMetricValue"] { font-size: clamp(1rem, 2vw, 1.65rem); }
    .monitor-legend { display: flex; flex-wrap: wrap; gap: .45rem .95rem; color: #d6e5db; font-size: .8rem; }
    .monitor-legend span { display: inline-flex; align-items: center; gap: .35rem; }
    .monitor-legend i { width: .68rem; height: .68rem; border-radius: 3px; background: var(--swatch); }
    @media (max-width: 720px) {
        .stMainBlockContainer { padding-top: 2rem; }
        .st-key-feed_placeholder, .st-key-fence_placeholder { min-height: 185px; }
    }
</style>
""", unsafe_allow_html=True)
cfg = load_config()
zone_settings = cfg.get("watch_zone", {})
defaults = WatchZone(**zone_settings)

st.title("Wildlife Watch Zone")

with st.sidebar:
    st.header("Watch zone")
    left, right = st.slider("Horizontal range (%)", 0, 100, (
        round(defaults.left * 100), round(defaults.right * 100)
    ), on_change=clear_analysis_results)
    top, bottom = st.slider("Vertical range (%)", 0, 100, (
        round(defaults.top * 100), round(defaults.bottom * 100)
    ), on_change=clear_analysis_results)
    st.caption("The blue outline controls which detections can trigger an alert.")
    valid_zone = left < right and top < bottom
    if not valid_zone:
        st.error("Give the watch zone a positive width and height.")
    cfg["watch_zone"] = dict(left=left / 100, top=top / 100, right=right / 100, bottom=bottom / 100)

    with st.expander("Detection settings"):
        cfg["decision"]["accept_confidence"] = st.slider(
            "Confidence threshold", 0.30, 0.95, float(cfg["decision"]["accept_confidence"]), 0.05,
            on_change=clear_analysis_results,
        )
        cfg["decision"]["confirm_frames"] = st.slider(
            "Video confirmation frames", 1, cfg["decision"]["buffer_frames"],
            int(cfg["decision"]["confirm_frames"]), on_change=clear_analysis_results,
        )

tab_live, tab_img, tab_vid, tab_log = st.tabs(["Monitor", "Photo", "Video", "Activity log"])

with tab_live:
    render_live(cfg, valid_zone)

with tab_img:
    uploaded = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"], key="photo",
                                on_change=clear_result, args=("photo_result",))
    if uploaded and valid_zone:
        frame = cv2.imdecode(np.frombuffer(uploaded.getbuffer(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is not None:
            with st.expander("Preview watch zone"):
                st.image(draw_zone(frame, WatchZone(**cfg["watch_zone"])), channels="BGR")
    photo_detail = st.checkbox("Scan overlapping photo tiles", on_change=clear_result, args=("photo_result",))
    photo_probe = st.checkbox("Test sensitivity of the strongest animal box", on_change=clear_result,
                              args=("photo_result",))
    if st.button("Analyze photo", type="primary", disabled=not (uploaded and valid_zone)):
        clear_result("photo_result")
        try:
            with st.spinner("Analyzing photo..."):
                st.session_state["photo_result"] = analyze_upload(uploaded, detail=photo_detail, probe=photo_probe)
        except (OSError, ValueError) as exc:
            st.error(str(exc))
    result = st.session_state.get("photo_result")
    if result:
        image_column, summary_column = st.columns([3, 2])
        image_column.image(result["media"])
        image_column.download_button("Download annotated photo", result["media"], result["filename"], mime="image/jpeg")
        summary_column.metric("Watch zone status", result["status"])
        feedback = summary_column.warning if result["status"] in WILDLIFE_STATUSES else summary_column.info
        feedback(result["reason"])
        if result["detections"]:
            summary_column.dataframe(pd.DataFrame([{
                "Group": LABELS[d["cls"]], "Object": d["raw_label"],
                "Confidence": round(d["confidence"], 2), "In zone": d["in_zone"],
            } for d in result["detections"]]), hide_index=True)
        if explanation := result.get("explanation"):
            with st.expander("Why this image has this status"):
                st.json(explanation, expanded=1)
                st.download_button("Download decision trace", json.dumps(explanation, indent=2),
                                   "decision.json", mime="application/json")
                if image := result.get("sensitivity_image"):
                    st.image(image, caption="Occlusion sensitivity test")

with tab_vid:
    uploaded = st.file_uploader("Upload a recording", type=["mp4", "mov", "avi", "webm"], key="recording",
                                on_change=clear_result, args=("video_result",))
    limit = st.number_input("Process only the first N seconds (0 = whole clip)", 0, 600, 30,
                            on_change=clear_result, args=("video_result",))
    video_detail = st.checkbox("Scan overlapping tiles in sampled frames", on_change=clear_result,
                               args=("video_result",))
    if st.button("Analyze video", type="primary", disabled=not (uploaded and valid_zone)):
        clear_result("video_result")
        bar = st.progress(0.0, text="Analyzing video...")
        try:
            st.session_state["video_result"] = analyze_upload(
                uploaded, video=True, max_seconds=limit or None, detail=video_detail,
                progress=lambda p: bar.progress(p, text="Analyzing video..."),
            )
        except (OSError, ValueError) as exc:
            st.error(str(exc))
        finally:
            bar.empty()
    result = st.session_state.get("video_result")
    if result:
        left_metric, right_metric = st.columns(2)
        left_metric.metric("Wildlife events", len(result["wildlife_events"]))
        right_metric.metric("Frames analyzed", result["frames_processed"])
        st.video(result["media"], format=result["video_mime"])
        st.download_button("Download annotated video", result["media"], result["filename"],
                           mime=result["video_mime"])
        if result["wildlife_events"]:
            st.dataframe(pd.DataFrame(result["wildlife_events"]), hide_index=True)
        else:
            st.info("No confirmed wildlife in the watch zone.")
        with st.expander("Review sampled frames"):
            st.dataframe(pd.DataFrame(result["events"]), hide_index=True, height=280)
        if last_trace := result.get("last_explanation"):
            with st.expander("Why the last analyzed frame has this status"):
                st.json(last_trace, expanded=1)

with tab_log:
    path = resolve(cfg, cfg["logging"]["event_log"])
    if Path(path).exists():
        rows = pd.read_csv(path)
        st.dataframe(rows.tail(300), hide_index=True, height=480)
        st.download_button("Download activity CSV", rows.to_csv(index=False),
                           file_name="activity.csv", mime="text/csv")
    else:
        st.info("Analyze a photo or video to start the activity log.")
