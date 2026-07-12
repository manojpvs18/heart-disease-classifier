"""
app/logging_config.py
========================
Structured JSON logging for API requests — written to stdout so it is
captured automatically by Docker/Kubernetes log drivers (`docker logs`,
`kubectl logs`, and any log-aggregation stack pointed at container stdout).
"""

import logging
import json
import sys
import time


class JSONFormatter(logging.Formatter):
    def format(self, record):
        payload = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "extra_fields"):
            payload.update(record.extra_fields)
        return json.dumps(payload)


def setup_logging(level=logging.INFO):
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    return root


def log_request(logger, *, method, path, status_code, latency_ms, extra=None):
    """Emit one structured log line per API request."""
    fields = {
        "event": "api_request",
        "method": method,
        "path": path,
        "status_code": status_code,
        "latency_ms": round(latency_ms, 3),
    }
    if extra:
        fields.update(extra)

    record = logging.LogRecord(
        name="heart_disease_api", level=logging.INFO, pathname="", lineno=0,
        msg="request handled", args=(), exc_info=None,
    )
    record.extra_fields = fields
    logger.handle(record)
