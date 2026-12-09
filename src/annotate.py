"""Draw a virtual watch zone and detection evidence on source frames."""

import cv2

from .classes import COLORS, UNKNOWN
from .decision import CLEAR, LIVESTOCK_PRESENT, PERSON_PRESENT, WILDLIFE, WILDLIFE_WITH_PERSON

STATUS_COLORS = {
    CLEAR: (92, 110, 25),
    WILDLIFE: (40, 40, 195),
    WILDLIFE_WITH_PERSON: (106, 55, 158),
    LIVESTOCK_PRESENT: (25, 127, 153),
    PERSON_PRESENT: (150, 98, 36),
}
ZONE_COLOR = (230, 195, 14)


def draw_zone(frame, zone):
    output = frame.copy()
    h, w = output.shape[:2]
    left_top, right_bottom = zone.pixel_bounds(w, h)
    cv2.rectangle(output, left_top, right_bottom, ZONE_COLOR, max(2, round(min(w, h) / 300)))
    return output


def draw(frame, detections, zone, status, extra=""):
    output = draw_zone(frame, zone)
    h, w = output.shape[:2]
    scale = max(0.35, min(w, h) / 900.0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, round(2 * scale))
    for det in detections:
        if det["cls"] == UNKNOWN:
            continue
        x1, y1, x2, y2 = det["box"]
        color = COLORS[det["cls"]]
        cv2.rectangle(output, (x1, y1), (x2, y2), color, max(1, round(3 * scale)))
        if det["in_zone"]:
            cv2.circle(output, ((x1 + x2) // 2, min(h - 1, y2)), max(2, round(4 * scale)), ZONE_COLOR, -1)
        text = f"{det['raw_label'].capitalize()} {det['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(text, font, 0.55 * scale, thickness)
        y = max(th + 4, y1)
        x = max(0, min(w - tw - 8, x1))
        cv2.rectangle(output, (x, y - th - 4), (x + tw + 8, y), color, -1)
        cv2.putText(output, text, (x + 4, y - 2), font, 0.55 * scale, (255, 255, 255), thickness, cv2.LINE_AA)

    band_h = max(24, round(42 * scale))
    footer_y = max(0, h - band_h)
    cv2.rectangle(output, (0, footer_y), (w, h), STATUS_COLORS[status], -1)
    caption = f"WATCH ZONE  |  {status}"
    if extra:
        caption = f"{caption}  |  {extra}"
    cv2.putText(output, caption, (12, h - max(6, round(11 * scale))), font,
                0.65 * scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return output
