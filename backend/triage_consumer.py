"""
Read alerts from Kafka and open a triage record for each one.

    python -m backend.triage_consumer

Kafka can deliver a message more than once, for example after a crash. That is safe here: the
offset is committed only after the record is saved, and alert_event_id is unique, so a repeated
message changes nothing. Messages that can't be read go to DEAD_LETTER_TOPIC.
"""
from __future__ import annotations

import signal

from confluent_kafka import Consumer, KafkaError, KafkaException, Message, Producer
from confluent_kafka.admin import AdminClient, NewTopic
from pydantic import ValidationError
from sqlalchemy.dialects.postgresql import insert

from backend.database import engine
from backend.events import ALERTS_TOPIC, DEAD_LETTER_TOPIC, AlertEvent, bootstrap_servers
from backend.logging_config import get_logger, setup_logging
from backend.models import triage_records

log = get_logger("backend.triage_consumer")

GROUP_ID = "triage"
HIGH_PRIORITY_SCORE = 0.6


def priority(anomaly_score: float) -> str:
    return "HIGH" if anomaly_score >= HIGH_PRIORITY_SCORE else "MEDIUM"


def save_triage_record(event: AlertEvent) -> bool:
    """Open a triage record. Returns False if this alert already has one."""
    with engine.begin() as conn:
        result = conn.execute(
            insert(triage_records)
            .values(
                alert_event_id=event.alert_event_id,
                engine_id=event.engine_id,
                cycle=event.cycle,
                anomaly_score=event.anomaly_score,
                priority=priority(event.anomaly_score),
            )
            .on_conflict_do_nothing(index_elements=["alert_event_id"])
            .returning(triage_records.c.id)
        )
        return result.first() is not None


def handle(message: Message, dead_letters: Producer) -> None:
    """Process one message. Raises if it can't be stored, so that its offset isn't committed."""
    try:
        event = AlertEvent.model_validate_json(message.value() or b"")
    except ValidationError as exc:
        log.error("alert_event_invalid", extra={
            "partition": message.partition(), "offset": message.offset(), "error": str(exc)[:300],
        })
        dead_letters.produce(DEAD_LETTER_TOPIC, key=message.key(), value=message.value())
        if dead_letters.flush(10):
            raise RuntimeError("Could not write to the dead letter topic.")
        return

    created = save_triage_record(event)
    log.info("triage_record_created" if created else "triage_record_exists", extra={
        "alert_event_id": str(event.alert_event_id), "engine_id": event.engine_id,
    })


def create_topics() -> None:
    """Create both topics if they don't exist yet."""
    admin = AdminClient({"bootstrap.servers": bootstrap_servers()})
    futures = admin.create_topics([
        NewTopic(ALERTS_TOPIC, num_partitions=3, replication_factor=1),
        NewTopic(DEAD_LETTER_TOPIC, num_partitions=1, replication_factor=1),
    ])
    for future in futures.values():
        try:
            future.result()
        except KafkaException as exc:
            if exc.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                raise


class TriageConsumer:
    def __init__(self, group_id: str = GROUP_ID):
        self.running = True
        self._dead_letters = Producer({"bootstrap.servers": bootstrap_servers()})
        self._consumer = Consumer({
            "bootstrap.servers": bootstrap_servers(),
            "group.id": group_id,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
        })
        self._consumer.subscribe([ALERTS_TOPIC])

    def stop(self, *_) -> None:
        self.running = False

    def poll_once(self, timeout: float = 1.0) -> bool:
        """Handle the next message. Returns False if there was none."""
        message = self._consumer.poll(timeout)
        if message is None:
            return False
        if message.error():
            raise KafkaException(message.error())
        handle(message, self._dead_letters)
        self._consumer.commit(message, asynchronous=False)
        return True

    def run(self) -> None:
        log.info("triage_consumer_started", extra={"topic": ALERTS_TOPIC})
        try:
            while self.running:
                self.poll_once()
        finally:
            self._consumer.close()


def main() -> None:
    setup_logging()
    if not bootstrap_servers():
        raise SystemExit("KAFKA_BOOTSTRAP_SERVERS is not set.")
    create_topics()
    consumer = TriageConsumer()
    signal.signal(signal.SIGINT, consumer.stop)
    signal.signal(signal.SIGTERM, consumer.stop)
    consumer.run()


if __name__ == "__main__":
    main()
