import pandas as pd

from backend import storage


def test_sqlite_storage_round_trip(tmp_path, monkeypatch):
    db_path = tmp_path / "nested" / "aerosense.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(storage, "_database_path", lambda: db_path)

    storage.init_db()
    sample = pd.DataFrame(
        [
            {
                "engine_id": 1,
                "cycle": 10,
                "anomaly": False,
                "anomaly_score": 0.12,
                "deviation_index": 0.4,
            },
            {
                "engine_id": 2,
                "cycle": 20,
                "anomaly": True,
                "anomaly_score": 0.91,
                "deviation_index": 1.8,
            },
        ]
    )

    storage.save_observations(sample)
    storage.init_db()  # Initialization must be safe to repeat.

    history = storage.load_history(limit=10)
    alerts = storage.load_alerts(limit=10)

    assert db_path.exists()
    assert len(history) == 2
    assert len(alerts) == 1
    assert int(alerts.iloc[0]["engine_id"]) == 2
