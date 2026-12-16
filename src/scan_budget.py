"""Equal-work replay slots with a hard rolling cap on auxiliary inference."""

from collections import deque
from math import isfinite


HOUR_MS = 3_600_000
SCHEDULES = ("coco_only", "periodic_aux", "selective_recheck")
TRIGGERS = ("fence_proximity", "low_track_confidence", "ir")


def periodic_deadlines(timestamps_ms, cap):
    """Place one deadline at or after each interval on the selected frame grid."""
    if type(cap) is not int or cap < 0:
        raise ValueError("The auxiliary scan cap must be a nonnegative integer.")
    if cap == 0:
        return []
    interval = (HOUR_MS + cap - 1) // cap
    deadline = float("-inf")
    deadlines = []
    for timestamp in timestamps_ms:
        if timestamp >= deadline:
            deadlines.append(timestamp)
            deadline = timestamp + interval
    return deadlines


class ScanBudget:
    def __init__(self, schedule, cap, deadlines):
        if schedule not in SCHEDULES or type(cap) is not int or cap < 0:
            raise ValueError("Choose a valid schedule and a nonnegative integer auxiliary scan cap.")
        self.schedule = schedule
        self.cap = cap
        self.deadlines = deque(deadlines)
        self.grants = deque()
        self.last_timestamp = float("-inf")
        self.spent_slot = False
        self.used = 0

    def claim(self, timestamp_ms, trigger):
        """Spend a slot before making an auxiliary call, including calls that fail."""
        if not isfinite(timestamp_ms) or timestamp_ms <= self.last_timestamp:
            raise ValueError("Scan timestamps must increase strictly.")
        if trigger is not None and trigger not in TRIGGERS:
            raise ValueError(f"Unknown selective trigger {trigger!r}.")
        self.last_timestamp = timestamp_ms
        while self.deadlines and self.deadlines[0] < timestamp_ms:
            self.deadlines.popleft()
            self.spent_slot = False
        if self.schedule == "coco_only" or not self.cap or not self.deadlines:
            return None

        due = timestamp_ms == self.deadlines[0]
        if self.schedule == "periodic_aux":
            reason = "periodic" if due else None
        else:
            reason = trigger or ("fallback_sweep" if due else None)

        spent = self.spent_slot
        if due:
            self.deadlines.popleft()
            self.spent_slot = False
        if spent or reason is None:
            return None

        while self.grants and self.grants[0] <= timestamp_ms - HOUR_MS:
            self.grants.popleft()
        if len(self.grants) >= self.cap:
            return None
        self.grants.append(timestamp_ms)
        self.used += 1
        self.spent_slot = not due
        return reason
