"""
Publish confirmed alerts to Kafka.

Set KAFKA_BOOTSTRAP_SERVERS to turn this on. Without it, nothing is published and the API works
as before. Kafka never blocks or fails a request: messages are sent by a background thread, and
delivery problems are only logged. The alert itself is already saved in alert_events.

Messages use the engine id as their key, so the alerts of one engine stay in order.
"""
from __future__ import annotations

import os
import threading
from datetime import datetime, timezone
from uuid import UUID

from confluent_kafka import KafkaException, Producer
from pydantic import BaseModel, Field

from backend.logging_config import get_logger

log = get_logger("backend.events")

ALERTS_TOPIC = "anomaly-alerts"
DEAD_LETTER_TOPIC = "anomaly-alerts.dead-letter"

_producer: Producer | None = None
_producer_lock = threading.Lock()


class AlertEvent(BaseModel):
    """The message on ALERTS_TOPIC, as JSON."""
    alert_event_id: UUID
    engine_id: int
    cycle: int
    anomaly_score: float = Field(ge=0, le=1)
    confidence: float = Field(ge=0, le=1)
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


def bootstrap_servers() -> str:
    return os.getenv("KAFKA_BOOTSTRAP_SERVERS", "")


def _get_producer() -> Producer:
    global _producer
    with _producer_lock:
        if _producer is None:
            _producer = Producer({
                "bootstrap.servers": bootstrap_servers(),
                "enable.idempotence": True,    # a retry can't write the same message twice
                "message.timeout.ms": 30_000,  # then give up and log it
            })
        return _producer


def _log_delivery(error, message) -> None:
    if error is not None:
        log.error("alert_event_not_delivered", extra={"error": str(error)})


def publish_alert(event: AlertEvent) -> bool:
    """Queue one alert for Kafka. Returns False if it wasn't queued."""
    if not bootstrap_servers():
        return False
    try:
        producer = _get_producer()
        producer.produce(
            ALERTS_TOPIC,
            key=str(event.engine_id),
            value=event.model_dump_json(),
            on_delivery=_log_delivery,
        )
        producer.poll(0)  # runs the delivery callbacks of earlier messages
        return True
    except (KafkaException, BufferError) as exc:
        log.error("alert_event_not_queued", extra={"error": str(exc)})
        return False


def flush(timeout: float = 5.0) -> None:
    """Send what is still queued. Called when the API shuts down."""
    if _producer is not None:
        unsent = _producer.flush(timeout)
        if unsent:
            log.error("alert_events_lost_at_shutdown", extra={"count": unsent})
