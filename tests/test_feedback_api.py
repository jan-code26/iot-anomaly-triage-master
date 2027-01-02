"""
Integration tests for POST /feedback and GET /admin/retraining-status.
Uses FastAPI TestClient and needs a database with the tables from create_schema.py.
"""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import insert, select

from backend.database import engine
from backend.main import app
from backend.models import alert_events, human_feedback, telemetry_windows

client = TestClient(app)

UNKNOWN_ALERT_ID = "00000000-0000-0000-0000-000000000000"


@pytest.fixture
def alert_id():
    """Save one alert to give feedback on."""
    with engine.begin() as conn:
        window_id = conn.execute(
            insert(telemetry_windows)
            .values(engine_id=1, cycle=1)
            .returning(telemetry_windows.c.id)
        ).scalar_one()
        return str(conn.execute(
            insert(alert_events)
            .values(telemetry_window_id=window_id, anomaly_score=0.6, decision="ALERT", confidence=0.6)
            .returning(alert_events.c.id)
        ).scalar_one())


def _saved_alert(alert_id):
    with engine.connect() as conn:
        return conn.execute(
            select(alert_events.c.decision, alert_events.c.confidence)
            .where(alert_events.c.id == alert_id)
        ).one()


@pytest.mark.parametrize("label", ["TRUE_POSITIVE", "FALSE_POSITIVE", "UNCERTAIN"])
def test_feedback_is_saved(alert_id, label):
    resp = client.post("/feedback", json={"alert_event_id": alert_id, "label": label})
    assert resp.status_code == 201, resp.text
    assert resp.json()["label"] == label

    with engine.connect() as conn:
        saved = conn.execute(
            select(human_feedback.c.label).where(human_feedback.c.alert_event_id == alert_id)
        ).scalars().all()
    assert saved == [label]


def test_feedback_leaves_the_decision_alone_by_default(alert_id):
    client.post("/feedback", json={"alert_event_id": alert_id, "label": "FALSE_POSITIVE"})
    assert tuple(_saved_alert(alert_id)) == ("ALERT", 0.6)


def test_feedback_override_updates_the_alert(alert_id):
    resp = client.post(
        "/feedback",
        json={"alert_event_id": alert_id, "label": "FALSE_POSITIVE", "override": True},
    )
    assert resp.status_code == 201, resp.text
    assert tuple(_saved_alert(alert_id)) == ("FALSE_POSITIVE", 1.0)


def test_feedback_on_an_unknown_alert_returns_404():
    resp = client.post("/feedback", json={"alert_event_id": UNKNOWN_ALERT_ID, "label": "UNCERTAIN"})
    assert resp.status_code == 404


def test_retraining_status_counts_definite_labels(alert_id):
    before = client.get("/admin/retraining-status")
    assert before.status_code == 200, before.text

    for label in ("TRUE_POSITIVE", "FALSE_POSITIVE", "UNCERTAIN"):
        client.post("/feedback", json={"alert_event_id": alert_id, "label": label})

    after = client.get("/admin/retraining-status").json()
    assert after["override_count"] == before.json()["override_count"] + 2
