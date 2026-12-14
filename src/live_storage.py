"""Bound optional timeline writes without evicting alert evidence."""

import json


class DecisionTraceWriter:
    def __init__(self, path, *, limit_bytes=None):
        if limit_bytes is not None and (type(limit_bytes) is not int or limit_bytes < 0):
            raise ValueError("logging.live_trace_limit_bytes must be a nonnegative integer or null.")
        self.path = path
        self.limit = limit_bytes
        self.bytes = 0
        self.omitted = 0
        self.state = "writing"

    def append(self, trace):
        # Stop at the first complete record that would exceed the cap.
        if self.state != "writing":
            self.omitted += 1
            return
        record = (json.dumps(trace, allow_nan=False) + "\n").encode("utf-8")
        if self.limit is not None and self.bytes + len(record) > self.limit:
            self.state = "limit_reached"
            self.omitted += 1
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("ab") as handle:
                handle.write(record)
        except OSError:
            self.state = "write_error"
            self.omitted += 1
            return
        self.bytes += len(record)

    def snapshot(self):
        return {"state": self.state, "bytes_written": self.bytes, "omitted_decisions": self.omitted}
