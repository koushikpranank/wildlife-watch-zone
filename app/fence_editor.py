"""Draw and check a virtual fence before starting the monitor."""

from base64 import b64encode
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

import cv2
import numpy as np
import streamlit as st
from streamlit.components.v1 import declare_component

from src.boundary import Boundary, draw_boundary, suggest_edge
from src.live_capture import open_capture


_canvas = declare_component("fence_canvas", path=str(Path(__file__).with_name("fence_canvas")))


def reference_image(source, timeout_ms):
    capture = open_capture(source, timeout_ms, decoder_threads=1)
    try:
        frame = None
        if capture.isOpened():
            deadline = monotonic() + (min(2, timeout_ms / 1000) if source.kind == "webcam" else 0)
            while True:
                ok, frame = capture.read()
                if ok and frame is not None and frame.size:
                    break
                frame = None
                if monotonic() >= deadline:
                    break
                sleep(0.04)
    finally:
        capture.release()
    if frame is None:
        raise ValueError("Could not read a reference frame. Check the source and camera permissions.")
    height, width = frame.shape[:2]
    scale = min(1, 960 / max(height, width))
    if scale < 1:
        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("Could not prepare a reference image.")
    return encoded.tobytes()


def edit_fence(default, source_key, load_reference, ready):
    state = st.session_state.get("fence_draft")
    if state is None or state["source"] != source_key:
        state = {"source": source_key, "revision": uuid4().hex, "boundary": Boundary(default) if default else None,
                 "image": None,
                 "suggestion": None}
        st.session_state["fence_draft"] = state
    if st.button("Load reference frame", type="primary" if state["image"] is None else "secondary",
                 disabled=not ready):
        try:
            state["image"] = load_reference()
        except (OSError, ValueError, cv2.error) as exc:
            st.error(str(exc) if isinstance(exc, ValueError) else "Could not load the reference frame.")
        else:
            state["revision"] = uuid4().hex
            state["suggestion"] = None
    image = state["image"]
    if image is None:
        with st.container(key="fence_placeholder"):
            st.markdown(":material/polyline:")
            st.subheader("Load a frame to draw")
            st.write("Click three or more corners around the area you want to monitor.")
        return None

    st.caption("Click around the area in order, or drag a numbered corner. Select Save fence when the outline is ready.")
    boundary = state["boundary"]
    result = _canvas(image="data:image/jpeg;base64," + b64encode(image).decode("ascii"),
                     points=boundary.points if boundary else (), revision=state["revision"], key="draw_fence")
    if isinstance(result, dict) and result.get("revision") == state["revision"]:
        try:
            changed = Boundary(result["points"])
        except (KeyError, TypeError, ValueError) as exc:
            st.error(str(exc) if isinstance(exc, ValueError) else "Invalid fence points.")
            return None
        if changed != boundary:
            state.update(boundary=changed, suggestion=None)
            st.rerun()

    if boundary is None:
        return None
    with st.expander("Suggest alignment from image edges"):
        st.caption("Choose a side close to a visible rail or ground edge. Check the proposed outline against the scene.")
        side = st.selectbox("Side to align", range(len(boundary.points)),
                            format_func=lambda i: f"{i + 1} to {(i + 1) % len(boundary.points) + 1}")
        if state.get("suggested_side") != side:
            state["suggestion"] = None
        requested = st.button("Suggest edge")
        if requested or state["suggestion"]:
            frame = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
        if requested:
            state["suggestion"] = suggest_edge(frame, boundary, side)
            state["suggested_side"] = side
            if state["suggestion"] is None:
                st.info("No clear nearby line for this side. Drag the corners closer or keep your points.")
        if suggestion := state["suggestion"]:
            preview = draw_boundary(draw_boundary(frame.copy(), boundary, (135, 135, 135)), suggestion)
            st.image(preview, channels="BGR", caption="Gray current outline · Mint suggested outline")
            if st.button("Use suggested outline"):
                state.update(boundary=suggestion, suggestion=None, revision=uuid4().hex)
                st.rerun()
    return boundary
