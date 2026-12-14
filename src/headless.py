"""Run and measure a headless live session from its supervising thread."""

import csv
import json
from pathlib import Path
from time import monotonic, process_time, sleep

import cv2
import psutil

from .live import ALERT_FIELDS, LiveSession


def monitor(source, cfg, output, *, seconds=None, interval=1.0, stopping=None, after_capture=False):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cfg["logging"]["out_dir"] = str(output)
    cv2.setNumThreads(1)
    session = LiveSession(source, cfg, render_preview=False)
    session.output.mkdir(parents=True, exist_ok=True)
    alerts = session.output / "alerts.csv"
    with alerts.open("w", newline="", encoding="utf-8") as log:
        csv.writer(log).writerow(ALERT_FIELDS)
    process = psutil.Process()
    started = monotonic()
    first_tick = None
    first_cpu = None
    last_tick = started
    last_cpu = process_time()
    peak_rss = 0
    elapsed = 0.0
    used_cpu = 0.0
    telemetry = output / "telemetry.csv"
    session.start()
    try:
        with telemetry.open("w", newline="", encoding="utf-8") as log:
            writer = csv.writer(log)
            writer.writerow(("seconds", "state", "cpu_one_core_pct", "rss_mib", "captured", "analyzed",
                             "read_interruptions", "discarded_after_selection", "alerts"))
            while True:
                current = session.snapshot()
                now, cpu = monotonic(), process_time()
                if current["captured"] and first_tick is None:
                    first_tick, first_cpu = now, cpu
                rss = process.memory_info().rss / 2**20
                peak_rss = max(peak_rss, rss)
                elapsed = now - first_tick if first_tick is not None else 0.0
                used_cpu = cpu - first_cpu if first_cpu is not None else 0.0
                due = seconds is not None and ((elapsed if after_capture else now - started) >= seconds)
                startup_timeout = after_capture and first_tick is None and now - started >= 60
                finished = not current["running"] or due or startup_timeout or (stopping and stopping.is_set())
                if finished or now - last_tick >= interval:
                    writer.writerow((round(now - started, 3), current["state"],
                                     round(100 * (cpu - last_cpu) / max(now - last_tick, 1e-6), 2),
                                     round(rss, 2), current["captured"], current["analyzed"],
                                     current["read_interruptions"], current["discarded_after_selection"],
                                     current["alert_count"]))
                    log.flush()
                    last_tick, last_cpu = now, cpu
                if finished:
                    break
                sleep(min(0.2, interval))
    except KeyboardInterrupt:
        pass
    finally:
        session.stop()
        session.thread.join(session.settings["timeout_ms"] / 1000 + 6)
    current = session.snapshot()
    captured, analyzed = current["captured"], current["analyzed"]
    discarded = current["discarded_after_selection"]
    summary = {
        "state": current["state"], "worker_stopped": not session.running(),
        "worker_pid": process.pid, "model": Path(cfg["detector"]["weights"]).name,
        "source": source.label, "alert_csv": str(alerts), "telemetry_csv": str(telemetry),
        "alerts": current["alert_count"], "measurement_seconds": round(elapsed, 3),
        "cpu_one_core_pct": round(100 * used_cpu / elapsed, 2) if elapsed else None,
        "sampled_peak_rss_mib": round(peak_rss, 2), "captured": captured, "analyzed": analyzed,
        "target_analysis_fps": session.settings["sample_fps"],
        "observed_analysis_fps": round(analyzed / elapsed, 3) if elapsed else None,
        "not_analyzed_pct": round(100 * (captured - analyzed) / captured, 2) if captured else None,
        "discarded_after_selection": discarded,
        "selected_frame_discard_pct": round(100 * discarded / (analyzed + discarded), 2)
        if analyzed + discarded else None,
        "read_interruptions": current["read_interruptions"],
        "timing": current["timing"],
        "trace_storage": current["trace_storage"],
        "external_alerts": current["external_alerts"],
        "playlist_exposure_seconds": session.reader.playlist_exposure(),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
