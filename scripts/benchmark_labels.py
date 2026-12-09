"""Match audited detections to hand-labeled reference boxes."""

from src.live_detector import overlap


def check_targets(detections, sample, frame_shape, confidence):
    height, width = frame_shape[:2]
    references = [tuple(value * (width if axis % 2 == 0 else height)
                        for axis, value in enumerate(target["box"])) for target in sample.get("targets", [])]
    targets = sample.get("targets", [])
    matches = sorted((
        (detection["confidence"], overlap(detection["box"], box), target_index, detection_index)
        for target_index, box in enumerate(references)
        for detection_index, detection in enumerate(detections)
        if detection["raw_label"] == targets[target_index]["label"]
    ), reverse=True)
    matched = {}
    used = set()
    for score, iou, target_index, detection_index in matches:
        if iou >= 0.5 and target_index not in matched and detection_index not in used:
            matched[target_index] = score
            used.add(detection_index)
    results = []
    for index, (target, reference) in enumerate(zip(targets, references)):
        candidates = sorted(((overlap(detection["box"], reference), detection) for detection in detections),
                            key=lambda item: item[0], reverse=True)
        scored = [(iou, detection) for iou, detection in candidates if iou >= 0.5]
        best_iou, best = scored[0] if scored else (0, {})
        results.append({
            "target": target["label"], "best_spatial_label": best.get("raw_label", ""),
            "best_spatial_iou": round(best_iou, 3), "best_spatial_score": round(best.get("confidence", 0), 3),
            "correct_label_at_detection_threshold": index in matched,
            "correct_label_at_confirmation_threshold": matched.get(index, 0) >= confidence,
        })
    return results
