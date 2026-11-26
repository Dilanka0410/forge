import json
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider, ReadableSpan
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

TELEMETRY_FILE = Path(".forge/telemetry.jsonl")
OTEL_SPANS_FILE = Path(".forge/otel_spans.jsonl")
TRANSCRIPT_FILE = Path(".forge/transcript.jsonl")

_WRITE_LOCK = threading.Lock()


class JSONLSpanExporter(SpanExporter):
    """OpenTelemetry SpanExporter persisting spans locally as JSONL (FR-17)."""

    def export(self, spans: tuple[ReadableSpan, ...] | list[ReadableSpan]) -> SpanExportResult:
        try:
            OTEL_SPANS_FILE.parent.mkdir(parents=True, exist_ok=True)
            lines = []
            for span in spans:
                ctx = span.get_span_context()
                parent_id = f"{span.parent.span_id:016x}" if span.parent else None
                record = {
                    "trace_id": f"{ctx.trace_id:032x}",
                    "span_id": f"{ctx.span_id:016x}",
                    "parent_span_id": parent_id,
                    "name": span.name,
                    "start_time_ns": span.start_time,
                    "end_time_ns": span.end_time,
                    "duration_ms": round(((span.end_time or 0) - (span.start_time or 0)) / 1_000_000, 3),
                    "attributes": dict(span.attributes or {}),
                    "status": span.status.status_code.name,
                }
                lines.append(json.dumps(record, default=str))
            with _WRITE_LOCK:
                with OTEL_SPANS_FILE.open("a", encoding="utf-8") as f:
                    for ln in lines:
                        f.write(ln + "\n")
            return SpanExportResult.SUCCESS
        except Exception:
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        return None


_PROVIDER_INITIALIZED = False


def get_tracer():
    global _PROVIDER_INITIALIZED
    if not _PROVIDER_INITIALIZED:
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(JSONLSpanExporter()))
        try:
            trace.set_tracer_provider(provider)
        except Exception:
            pass
        _PROVIDER_INITIALIZED = True
    return trace.get_tracer("forge")


@contextmanager
def trace_span(name: str, attributes: dict | None = None) -> Iterator:
    """Context manager emitting both an OpenTelemetry span and a live telemetry event."""
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as span:
        if attributes:
            for k, v in attributes.items():
                try:
                    span.set_attribute(k, v if isinstance(v, (str, int, float, bool)) else json.dumps(v, default=str))
                except Exception:
                    pass
        yield span


def emit_telemetry(span_type: str, data: dict, telemetry_file: Path | None = None) -> None:
    """Append structured telemetry event to .forge/telemetry.jsonl."""
    target = telemetry_file or TELEMETRY_FILE
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        record = {"timestamp": datetime.now(timezone.utc).isoformat(), "span": span_type, **data}
        with _WRITE_LOCK:
            with target.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, default=str) + "\n")
    except Exception:
        pass


def append_transcript(event_type: str, payload: dict) -> None:
    """FR-17: Append an event to the replayable JSONL transcript."""
    try:
        TRANSCRIPT_FILE.parent.mkdir(parents=True, exist_ok=True)
        entry = {"timestamp": datetime.now(timezone.utc).isoformat(), "event": event_type, **payload}
        with _WRITE_LOCK:
            with TRANSCRIPT_FILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, default=str) + "\n")
    except Exception:
        pass


def replay_transcript(path: Path | None = None) -> list[dict]:
    """Read and return ordered events from a JSONL transcript for replay/debugging."""
    target = path or TRANSCRIPT_FILE
    if not target.is_file():
        return []
    events: list[dict] = []
    for line in target.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except Exception:
            continue
    return events
