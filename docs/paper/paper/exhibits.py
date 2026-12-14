"""Paper exhibits derived from checked-in reference manifests and replay summaries."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
DATA = HERE / "data"
MEDIA = HERE / "media"
PANELS = json.loads((DATA / "image-credits.json").read_text())
M = json.loads((DATA / "metrics.json").read_text())

CLIPS = [
    ("Nairobi zebras", "8.44", "2"),
    ("Vitosha roe deer", "9.96", "1"),
    ("Peru Andean bear", "20.24", "1"),
    ("Bulgarian badger family", "30.12", "0"),
    ("Oregon black bear", "64.20", "1"),
    ("Compressed Peru copy", "20.24", "1"),
    ("Cattle control", "8.00", "0"),
]

FIGURES = {
    1: ("architecture.png", "FIGURE 1. Capture, on-device inference, the two alert rules, and local evidence. Offline review shares the detector and produces annotated media."),
    2: ("exposure.png", "FIGURE 2. Full replay duration by clip. The compressed infrared copy repeats the Peru bear crossing."),
    3: ("dataset_examples.png", "FIGURE 3. Frames from the evaluation recordings. The full view preserves object scale and background. Frame times refer to the prepared benchmark clips."),
    4: ("boundary.png", "FIGURE 4. Example polygon signed-distance states for an animal's bottom-center anchor. Strict arming and exit use consecutive qualifying observations on the same track."),
    5: ("memory.png", "FIGURE 5. Peak worker RSS in the seven-clip replay set and in the compressed Peru clip. Values are sampled maxima across replay workers."),
    6: ("compressed_timeline.png", "FIGURE 6. Observed times for the recovered compressed Peru track. The delay is measured in source time from the labeled first outside frame."),
}

def event_rows():
    labels = (("Five: COCO only", "five_coco"), ("Five: fence supplement", "five_supplement"),
              ("Seven: previous", "seven_previous"), ("Seven: updated", "seven_updated"))
    rows = []
    for name, key in labels:
        row = M[key]
        rows.append((name, f"{row['matched']}/{row['exits']}", row["missed"], row["unmatched"],
                     f"{row['cpu_pct_one_core']:.2f}", f"{row['peak_rss_mib']:.1f}"))
    return rows

TABLES = {
    1: ("TABLE I. Replay exposure and reference exit counts by recording.",
        ("Recording", "Seconds", "Exits"), CLIPS, (0.62, 0.20, 0.18)),
    2: ("TABLE II. Strict crossing results. Hits shows matched/labeled exits. FP counts unmatched alerts. CPU is percent of one core. RSS is sampled peak MiB.",
        ("Run", "Hits", "Miss", "FP", "CPU", "RSS"), event_rows(), (0.33, 0.16, 0.11, 0.12, 0.14, 0.14)),
    3: ("TABLE III. Separate presence and sparse box-matching pilots. Cattle alerts are clips with a false wildlife presence alert.",
        ("Configuration", "Cattle alerts", "Matched boxes"),
        [("COCO, night presence pilot", "0/21", "0/14 deer"),
         ("832 px, deer floor 0.10", "2/21", "6/14 deer"),
         ("832 px adaptive, deer floor 0.20", "0/21", "3/14 deer"),
         ("COCO, full-frame cattle audit", "—", "17/39 cattle"),
         ("COCO, marked cattle crop", "—", "24/39 cattle")],
        (0.50, 0.22, 0.28)),
}
