"""Constant-space measurements of completed analysis and discarded selections."""


class LiveTiming:
    def __init__(self, sample_fps):
        self.long_gap_seconds = 1.5 / sample_fps
        self.last_sample = None
        self.frames_between_selections = 0
        self.expired_selections = 0
        self.long_analysis_gaps = 0
        self.longest_gap = 0.0
        self.peak_detection = 0.0
        self.additional_passes = 0

    def discard(self, *, skipped):
        self.frames_between_selections += skipped
        self.expired_selections += 1

    def complete(self, *, generation, received, skipped, analysis_seconds, optional_passes):
        self.frames_between_selections += skipped
        if self.last_sample and self.last_sample[0] == generation:
            gap = received - self.last_sample[1]
            self.longest_gap = max(self.longest_gap, gap)
            self.long_analysis_gaps += gap > self.long_gap_seconds
        self.last_sample = (generation, received)
        self.peak_detection = max(self.peak_detection, analysis_seconds)
        self.additional_passes += optional_passes

    def snapshot(self):
        return {
            "frames_between_selections": self.frames_between_selections,
            "expired_selections": self.expired_selections,
            "long_analysis_gaps": self.long_analysis_gaps,
            "longest_analysis_gap_ms": round(self.longest_gap * 1000, 1),
            "peak_detection_ms": round(self.peak_detection * 1000, 1),
            "additional_passes": self.additional_passes,
        }
