"""
Unit tests for backend.agent.nodes — no database required.

_write_trace() inside each node opens its own engine.begin() connection.
When DATABASE_URL points at an unreachable server (our test dummy) that call
fails silently (try/except: pass) — which is the correct production behaviour.

We set DATABASE_URL before any backend import so database.py doesn't raise
a RuntimeError at module load time.
"""
import os

# Must be set before any backend.* import — database.py reads it at load time.
os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost/test_db")

import pytest  # noqa: E402

from backend.agent import nodes  # noqa: E402
from backend.agent.nodes import (  # noqa: E402
    causal_reasoner,
    decision_writer,
    ingest_validator,
    physics_veto,
    regime_classifier,
)
from backend.services import regime_classifier as regime_service  # noqa: E402

# ---------------------------------------------------------------------------
# Shared base state — all tests copy this and override what they need
# ---------------------------------------------------------------------------

BASE_STATE = {
    "engine_id": 1,
    "cycle": 50,
    "telemetry_window_id": "00000000-0000-0000-0000-000000000001",
    "alert_event_id": "00000000-0000-0000-0000-000000000002",
    "z_score": 0.4,
    "causal_score": 0.5,
    "combined_score": 0.45,
    "causal_details": {
        "sensor_3": 0.9,
        "sensor_4": 1.2,
        "sensor_9": 0.3,
        "sensor_11": 0.5,
        "sensor_15": 0.1,
    },
    "reading": {
        "op_setting_1": 0.0,
        "op_setting_2": 0.0003,
        "op_setting_3": 100.0,
        "sensor_3": 1590.0,
        "sensor_4": 1410.0,
        "sensor_9": 9070.0,
        "sensor_11": 47.6,
        "sensor_15": 8.44,
    },
    "stale_sensors": [],
    "data_quality_ok": True,
    "stale_causal_count": 0,
    "regime": "cluster_0",
    "causal_score_refined": 0.5,
    "physics_veto_applied": False,
    "from_cache": False,
    "cache_penalty": 1.0,
    "llm_explanation": None,
    "final_score": 0.0,
    "final_decision": "NORMAL",
    "final_confidence": 0.0,
    "agent_warnings": [],
}


# ---------------------------------------------------------------------------
# Node 1: ingest_validator
# ---------------------------------------------------------------------------

def test_ingest_validator_clean():
    """All 5 causal sensors present and not stale → data_quality_ok=True, count=0."""
    state = {**BASE_STATE, "stale_sensors": [], "reading": BASE_STATE["reading"]}
    result = ingest_validator(state)
    assert result["data_quality_ok"] is True
    assert result["stale_causal_count"] == 0


def test_ingest_validator_many_stale():
    """4 of 5 causal sensors stale → data_quality_ok=False, stale_causal_count=4."""
    state = {
        **BASE_STATE,
        "stale_sensors": ["sensor_3", "sensor_4", "sensor_9", "sensor_11"],
    }
    result = ingest_validator(state)
    assert result["data_quality_ok"] is False
    assert result["stale_causal_count"] == 4


def test_ingest_validator_none_reading_counts_as_stale():
    """A causal sensor with None in reading (not in stale_sensors) still counts."""
    reading = dict(BASE_STATE["reading"])
    reading["sensor_3"] = None
    reading["sensor_4"] = None
    state = {**BASE_STATE, "stale_sensors": [], "reading": reading}
    result = ingest_validator(state)
    assert result["stale_causal_count"] == 2
    assert result["data_quality_ok"] is True  # 2 <= 3 threshold


# ---------------------------------------------------------------------------
# Node 2: regime_classifier
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cluster, centroid", enumerate(regime_service._centroids))
def test_regime_classifier_picks_the_nearest_centroid(cluster, centroid):
    """A reading near the centre of a cluster is assigned to that cluster."""
    op_settings = {f"op_setting_{i}": value + 0.01 for i, value in enumerate(centroid, start=1)}
    state = {**BASE_STATE, "reading": {**BASE_STATE["reading"], **op_settings}}
    result = regime_classifier(state)
    assert result["regime"] == f"cluster_{cluster}"
    assert result["regime_multi_cluster"] is True


# ---------------------------------------------------------------------------
# Node 3: causal_reasoner
# ---------------------------------------------------------------------------

def test_causal_reasoner_recomputes_the_score_from_the_reading():
    """The score comes from the reading and its regime, not from the earlier causal_score."""
    state = {**BASE_STATE, "regime": "cluster_3"}
    scores = {
        causal_reasoner({**state, "causal_score": earlier})["causal_score_refined"]
        for earlier in (0.0, 0.42)
    }
    assert len(scores) == 1
    assert scores.pop() < 0.3  # a healthy sea-level reading


def test_causal_reasoner_scores_a_drifting_sensor_higher():
    drifting = {**BASE_STATE["reading"], "sensor_11": 49.0}
    healthy_score = causal_reasoner({**BASE_STATE, "regime": "cluster_3"})["causal_score_refined"]
    result = causal_reasoner({**BASE_STATE, "regime": "cluster_3", "reading": drifting})
    assert result["causal_score_refined"] > healthy_score
    assert max(result["causal_details"], key=result["causal_details"].get) == "sensor_11"


def test_causal_reasoner_without_sensor_values_scores_zero():
    result = causal_reasoner({**BASE_STATE, "reading": {}})
    assert result["causal_score_refined"] == 0.0


# ---------------------------------------------------------------------------
# Node 4: physics_veto
# ---------------------------------------------------------------------------

def test_physics_veto_no_buffer():
    """
    engine_id=999 has no G-test readings → should_run(999) is False → no veto.
    causal_score_refined passes through unchanged.
    """
    state = {**BASE_STATE, "engine_id": 999, "causal_score_refined": 0.8}
    result = physics_veto(state)
    # Empty buffer → should_run returns False → no veto
    assert result["physics_veto_applied"] is False
    assert result["causal_score_refined"] == 0.8


# ---------------------------------------------------------------------------
# Node 7: decision_writer
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("alpha, expected", [(0.7, 0.54), (1.0, 0.6)])
def test_decision_writer_score_math(monkeypatch, alpha, expected):
    """final_score = alpha * causal_score_refined + (1 - alpha) * z_score."""
    monkeypatch.setattr(nodes, "_load_blend_alpha", lambda is_multi_cluster: alpha)
    state = {**BASE_STATE, "z_score": 0.4, "causal_score_refined": 0.6, "cache_penalty": 1.0}
    assert decision_writer(state)["final_score"] == pytest.approx(expected)


def test_blend_alpha_depends_on_the_number_of_regimes():
    """Configured weights: 0.6 for one operating condition, pure causal (1.0) for several."""
    assert nodes._load_blend_alpha(is_multi_cluster=False) == 0.6
    assert nodes._load_blend_alpha(is_multi_cluster=True) == 1.0


def test_decision_writer_alerts_at_the_same_score_as_ingest():
    """A score of 0.35 is an ALERT before the agent runs, so it stays one afterwards."""
    state = {**BASE_STATE, "z_score": 0.35, "causal_score_refined": 0.35}
    assert decision_writer(state)["final_decision"] == "ALERT"


def test_decision_writer_uses_the_threshold_of_the_current_regime(monkeypatch):
    thresholds = {"cluster_0": 0.3, "cluster_4": 0.9}
    monkeypatch.setattr(regime_service, "get_alert_threshold", thresholds.get)
    state = {**BASE_STATE, "z_score": 0.5, "causal_score_refined": 0.5}
    assert decision_writer({**state, "regime": "cluster_0"})["final_decision"] == "ALERT"
    assert decision_writer({**state, "regime": "cluster_4"})["final_decision"] == "NORMAL"


def test_decision_writer_cache_penalty():
    """cache_penalty=0.7 reduces final_confidence by 30%."""
    state = {
        **BASE_STATE,
        "z_score": 0.7,
        "causal_score_refined": 0.7,
        "cache_penalty": 0.7,
        "from_cache": True,
    }
    result = decision_writer(state)
    # both scores are 0.7, so the blend is 0.7 whatever alpha is
    # make_decision(0.7) → ("ALERT", 0.7)
    # confidence after penalty = round(0.7 * 0.7, 4) = 0.49
    assert result["final_decision"] == "ALERT"
    assert result["final_confidence"] == pytest.approx(round(0.7 * 0.7, 4))


def test_decision_writer_no_penalty_when_one():
    """cache_penalty=1.0 → final_confidence is unchanged."""
    from backend.anomaly import make_decision

    state = {
        **BASE_STATE,
        "z_score": 0.7,
        "causal_score_refined": 0.7,
        "cache_penalty": 1.0,
        "from_cache": False,
    }
    result = decision_writer(state)
    _, expected_conf = make_decision(0.7)
    assert result["final_confidence"] == expected_conf
