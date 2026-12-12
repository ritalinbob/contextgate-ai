"""Structured JSON telemetry output compatible with Google Cloud Logging."""

import json
import sys

from contextgate.models import TelemetryEvent


def emit_telemetry(event: TelemetryEvent) -> None:
    """Write a single-line structured JSON telemetry event to stdout."""
    line = json.dumps(event.model_dump(mode="json"), separators=(",", ":"))
    sys.stdout.write(line + "\n")
    sys.stdout.flush()
