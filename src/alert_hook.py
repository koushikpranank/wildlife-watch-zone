"""Bounded, best-effort delivery of local alerts to a configured receiver."""

import json
from http.client import HTTPException
import os
from queue import Empty, Full, Queue
import subprocess
from threading import Event, Lock, Thread
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class AlertHook:
    def __init__(self, settings, allowed_statuses):
        url_env = settings.get("url_env")
        self.url = os.environ.get(url_env, "") if url_env else settings.get("url", "")
        self.command = settings.get("command")
        if sum(bool(item) for item in (url_env, settings.get("url"), self.command)) != 1:
            raise ValueError("Configure exactly one alert hook URL or command.")
        if url_env and not self.url:
            raise ValueError("The webhook URL environment variable is empty.")
        if not 0 < settings.get("timeout_seconds", 3) <= 30:
            raise ValueError("Alert hook timeout must be between 0 and 30 seconds.")
        if self.url:
            parsed = urlsplit(self.url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
                raise ValueError("Use an HTTP(S) webhook URL without embedded credentials.")
        if self.command and (not isinstance(self.command, list)
                             or not all(isinstance(arg, str) and arg for arg in self.command)):
            raise ValueError("An alert hook command must be a list of arguments.")
        self.statuses = frozenset(settings.get("statuses", allowed_statuses))
        if self.statuses - set(allowed_statuses):
            raise ValueError("Invalid external alert type.")
        capacity = settings.get("queue_size", 16)
        if type(capacity) is not int or not 1 <= capacity <= 256:
            raise ValueError("Alert hook queue size must be between 1 and 256.")
        self.queue = Queue(capacity)
        self.timeout = settings.get("timeout_seconds", 3)
        self.stopping = Event()
        self.lock = Lock()
        self.counts = dict(delivered=0, failed=0, dropped=0)
        self.thread = Thread(target=self._run, name="watch-zone-alert-hook", daemon=True)

    def start(self):
        self.thread.start()

    def close(self):
        self.stopping.set()
        self.thread.join(timeout=min(self.timeout + 0.15, 1.0))

    def counters(self):
        with self.lock:
            return {**self.counts, "queued": self.queue.qsize()}

    def submit(self, row):
        if row["status"] not in self.statuses:
            return
        try:
            self.queue.put_nowait(dict(row))
        except Full:
            with self.lock:
                self.counts["dropped"] += 1

    def _deliver(self, row):
        data = json.dumps(row).encode("utf-8")
        if self.command:
            subprocess.run(self.command, input=data, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=self.timeout, check=True)
        else:
            request = Request(self.url, data, headers={"Content-Type": "application/json"}, method="POST")
            with build_opener(NoRedirect).open(request, timeout=self.timeout) as response:
                if not 200 <= response.status < 300:
                    raise OSError("Webhook returned a non-success status.")

    def _run(self):
        while not self.stopping.is_set() or not self.queue.empty():
            try:
                row = self.queue.get(timeout=0.1)
            except Empty:
                continue
            try:
                self._deliver(row)
                result = "delivered"
            except (OSError, ValueError, HTTPException, subprocess.SubprocessError):
                result = "failed"
            with self.lock:
                self.counts[result] += 1
