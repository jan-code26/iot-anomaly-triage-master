"""
Tests for the Kafka alert events.

The tests in the last section need a broker, and are skipped unless KAFKA_BOOTSTRAP_SERVERS is set.
The ones that save triage records need the database.
"""
import json
import os
import time
import uuid

import pytest
from confluent_kafka import Consumer, Producer
from fastapi.testclient import TestClient
from sqlalchemy import select

from backend import events, triage_consumer
from backend.database import engine
from backend.main import app
from backend.models import triage_records
from tests.test_ingest import VALID_READING

needs_kafka = pytest.mark.skipif(
    not os.getenv("KAFKA_BOOTSTRAP_SERVERS"), reason="KAFKA_BOOTSTRAP_SERVERS is not set"
)

# Far from healthy on every sensor the scorers use.
BAD_READING = {**VALID_READING, "sensor_3": 1650.0, "sensor_4": 1500.0, "sensor_11": 50.0}


def make_event(**changes):
    values = {"alert_event_id": uuid.uuid4(), "engine_id": 7, "cycle": 120,
              "anomaly_score": 0.8, "confidence": 0.8}
    return events.AlertEvent(**{**values, **changes})


def saved_records(event):
    with engine.connect() as conn:
        return conn.execute(
            select(triage_records).where(triage_records.c.alert_event_id == event.alert_event_id)
        ).mappings().all()


@pytest.fixture
def new_producer(monkeypatch):
    """Let the test create its own producer instead of using the shared one."""
    monkeypatch.setattr(events, "_producer", None)


# ---------------------------------------------------------------------------
# Publishing
# ---------------------------------------------------------------------------

def test_nothing_is_published_without_kafka(monkeypatch, new_producer):
    monkeypatch.delenv("KAFKA_BOOTSTRAP_SERVERS", raising=False)
    assert events.publish_alert(make_event()) is False
    assert events._producer is None


def test_messages_are_keyed_by_engine(monkeypatch):
    class FakeProducer:
        sent = []

        def produce(self, topic, key, value, on_delivery):
            self.sent.append((topic, key, json.loads(value)))

        def poll(self, timeout):
            pass

    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "unused:9092")
    monkeypatch.setattr(events, "_producer", FakeProducer())
    event = make_event(engine_id=42)
    assert events.publish_alert(event) is True
    topic, key, value = FakeProducer.sent[0]
    assert (topic, key) == ("anomaly-alerts", "42")
    assert value["alert_event_id"] == str(event.alert_event_id)


def test_publishing_does_not_wait_for_a_broker_that_is_down(monkeypatch, new_producer):
    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "127.0.0.1:1")  # nothing listens here
    started = time.monotonic()
    assert events.publish_alert(make_event()) is True  # queued, and retried in the background
    assert time.monotonic() - started < 1
    events._producer.purge()


# ---------------------------------------------------------------------------
# Which readings are published
# ---------------------------------------------------------------------------

@pytest.fixture
def published(monkeypatch):
    app.state.limiter.reset()
    sent = []
    monkeypatch.setattr(events, "publish_alert", sent.append)
    return sent


def test_an_alert_is_published(published):
    body = TestClient(app).post("/ingest", json=BAD_READING).json()
    assert [str(event.alert_event_id) for event in published] == [body["alert_event_id"]]
    assert published[0].engine_id == BAD_READING["engine_id"]


def test_a_healthy_reading_is_not_published(published):
    assert TestClient(app).post("/ingest", json=VALID_READING).json()["decision"] == "NORMAL"
    assert published == []


@pytest.mark.parametrize("final_decision, count", [("UNCERTAIN", 0), ("ALERT", 1)])
def test_the_final_decision_of_the_agent_counts(monkeypatch, published, final_decision, count):
    monkeypatch.setattr("backend.agent.graph.run_triage_agent", lambda state: {
        "final_decision": final_decision, "final_score": 0.33, "final_confidence": 0.5,
    })
    body = TestClient(app).post("/ingest", json=BAD_READING).json()
    assert body["decision"] == "ALERT"  # the decision before the agent ran
    assert [event.anomaly_score for event in published] == [0.33] * count


# ---------------------------------------------------------------------------
# Triage records
# ---------------------------------------------------------------------------

def test_priority_depends_on_the_score():
    assert triage_consumer.priority(0.59) == "MEDIUM"
    assert triage_consumer.priority(0.60) == "HIGH"


def test_a_repeated_event_opens_one_record():
    event = make_event()
    assert triage_consumer.save_triage_record(event) is True
    assert triage_consumer.save_triage_record(event) is False
    assert [record["priority"] for record in saved_records(event)] == ["HIGH"]


def test_recent_triage_records_are_returned():
    event = make_event()
    triage_consumer.save_triage_record(event)
    records = TestClient(app).get("/triage/recent", params={"limit": 1}).json()
    assert [record["alert_event_id"] for record in records] == [str(event.alert_event_id)]


# ---------------------------------------------------------------------------
# With a real broker
# ---------------------------------------------------------------------------

@pytest.fixture
def consumer():
    """A consumer that starts at the end of the topic, so it only sees this test's messages."""
    triage_consumer.create_topics()
    consumer = start_consumer(f"test-{uuid.uuid4()}", skip_old=True)
    yield consumer
    consumer._consumer.close()


def start_consumer(group_id, skip_old=False):
    consumer = triage_consumer.TriageConsumer(group_id)
    if skip_old:
        while not consumer._consumer.assignment():
            consumer._consumer.poll(0.2)
        for partition in consumer._consumer.assignment():
            _, partition.offset = consumer._consumer.get_watermark_offsets(partition)
            consumer._consumer.seek(partition)
            consumer._consumer.commit(offsets=[partition], asynchronous=False)
    return consumer


def handle_messages(consumer, count, seconds=20):
    deadline = time.monotonic() + seconds
    while count and time.monotonic() < deadline:
        count -= consumer.poll_once(0.5)
    assert count == 0, f"{count} message(s) did not arrive"


@needs_kafka
def test_an_alert_travels_through_kafka_to_a_triage_record(consumer):
    event = make_event()
    assert events.publish_alert(event)
    events.flush()
    handle_messages(consumer, 1)
    record, = saved_records(event)
    assert (record["engine_id"], record["cycle"]) == (7, 120)


@needs_kafka
def test_a_message_is_read_again_if_saving_failed(monkeypatch):
    triage_consumer.create_topics()
    group_id = f"test-{uuid.uuid4()}"
    first = start_consumer(group_id, skip_old=True)
    event = make_event()
    events.publish_alert(event)
    events.flush()

    def database_is_down(_):
        raise ConnectionError("database is down")

    with monkeypatch.context() as patch:
        patch.setattr(triage_consumer, "save_triage_record", database_is_down)
        with pytest.raises(ConnectionError):
            handle_messages(first, 1)
    first._consumer.close()
    assert saved_records(event) == []

    handle_messages(start_consumer(group_id), 1)
    assert len(saved_records(event)) == 1


@needs_kafka
def test_an_invalid_message_is_set_aside_and_the_next_one_is_handled(consumer):
    marker = f"not json {uuid.uuid4()}".encode()
    producer = Producer({"bootstrap.servers": events.bootstrap_servers()})
    event = make_event()
    for value in (marker, event.model_dump_json()):
        producer.produce(events.ALERTS_TOPIC, key="7", value=value)
    producer.flush(10)
    handle_messages(consumer, 2)
    assert len(saved_records(event)) == 1

    dead_letters = Consumer({"bootstrap.servers": events.bootstrap_servers(),
                             "group.id": f"test-{uuid.uuid4()}", "auto.offset.reset": "earliest"})
    dead_letters.subscribe([events.DEAD_LETTER_TOPIC])
    values, deadline = [], time.monotonic() + 20
    while marker not in values and time.monotonic() < deadline:
        message = dead_letters.poll(0.5)
        if message is not None and not message.error():
            values.append(message.value())
    dead_letters.close()
    assert marker in values
