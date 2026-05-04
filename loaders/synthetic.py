"""Generate synthetic ICU vitals with deterministic septic deterioration on two patients.

The no-credentialing data path — useful for local development and the included
eval scenarios. Patients 14 and 17 deterministically drift toward sepsis (rising
HR / RR / temp, falling BP); all others stay stable. This is the ground truth
the eval scenarios in evals/scenarios.py check against.

For real labeled data (PhysioNet 2019 Sepsis Challenge, MIMIC-IV), see the
"Data sources" section of README.md — those paths require credentialing and
are not committed to this repo.
"""
import random
from datetime import datetime, timedelta

from db.vitals import get_connection, init_db

PATIENT_COUNT = 20
DETERIORATING = {14, 17}
ADMISSION_REASONS = [
    "Pneumonia",
    "Post-surgical recovery",
    "Cardiac monitoring",
    "Trauma",
    "Respiratory failure",
    "Stroke observation",
]


def make_patients(rng: random.Random) -> list[tuple]:
    return [
        (
            i,
            f"Patient {i}",
            rng.randint(40, 85),
            rng.choice(["F", "M"]),
            rng.choice(ADMISSION_REASONS),
            "synthetic",
        )
        for i in range(1, PATIENT_COUNT + 1)
    ]


def baseline(rng: random.Random) -> dict:
    return {
        "heart_rate": rng.randint(65, 85),
        "spo2": rng.randint(96, 100),
        "bp_systolic": rng.randint(115, 130),
        "bp_diastolic": rng.randint(70, 82),
        "temperature": round(rng.uniform(36.6, 37.2), 1),
        "respiratory_rate": rng.randint(12, 18),
    }


def septic_drift(hours: float) -> dict:
    """Offsets that ramp linearly to peak at 6h of drift."""
    p = min(hours / 6.0, 1.0)
    return {
        "heart_rate": int(25 * p),
        "spo2": -int(3 * p),
        "bp_systolic": -int(22 * p),
        "bp_diastolic": -int(15 * p),
        "temperature": round(1.6 * p, 1),
        "respiratory_rate": int(9 * p),
    }


def vitals_for(patient_id: int, drift_hours: float, rng: random.Random) -> dict:
    v = baseline(rng)
    if patient_id in DETERIORATING and drift_hours > 0:
        d = septic_drift(drift_hours)
        v["heart_rate"] += d["heart_rate"] + rng.randint(-3, 3)
        v["spo2"] = max(88, v["spo2"] + d["spo2"] + rng.randint(-1, 1))
        v["bp_systolic"] += d["bp_systolic"] + rng.randint(-4, 4)
        v["bp_diastolic"] += d["bp_diastolic"] + rng.randint(-3, 3)
        v["temperature"] = round(
            v["temperature"] + d["temperature"] + rng.uniform(-0.2, 0.2), 1
        )
        v["respiratory_rate"] += d["respiratory_rate"] + rng.randint(-1, 1)
    else:
        v["heart_rate"] += rng.randint(-5, 5)
        v["spo2"] = min(100, max(94, v["spo2"] + rng.randint(-1, 1)))
        v["bp_systolic"] += rng.randint(-4, 4)
        v["temperature"] = round(v["temperature"] + rng.uniform(-0.2, 0.2), 1)
    return v


def backfill(hours: int = 12, interval_seconds: int = 5) -> None:
    init_db()
    conn = get_connection()
    rng = random.Random(42)

    conn.execute("DELETE FROM vitals")
    conn.execute("DELETE FROM patients")
    conn.executemany(
        "INSERT INTO patients VALUES (?, ?, ?, ?, ?, ?)",
        make_patients(rng),
    )

    now = datetime.now().replace(microsecond=0)
    start = now - timedelta(hours=hours)
    drift_started_at = {
        14: now - timedelta(hours=4),
        17: now - timedelta(hours=5),
    }

    rows: list[tuple] = []
    ts = start
    while ts <= now:
        for pid in range(1, PATIENT_COUNT + 1):
            if pid in DETERIORATING and ts >= drift_started_at[pid]:
                drift_hours = (ts - drift_started_at[pid]).total_seconds() / 3600
            else:
                drift_hours = 0
            v = vitals_for(pid, drift_hours, rng)
            rows.append((
                ts, pid,
                v["heart_rate"], v["spo2"],
                v["bp_systolic"], v["bp_diastolic"],
                v["temperature"], v["respiratory_rate"],
                None,  # sepsis_label — populated only by labeled real datasets
            ))
        ts += timedelta(seconds=interval_seconds)

    conn.executemany(
        "INSERT INTO vitals VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.close()
    print(
        f"Backfilled {len(rows):,} rows ({hours}h, {PATIENT_COUNT} patients, "
        f"{len(DETERIORATING)} drifting toward sepsis)"
    )


if __name__ == "__main__":
    backfill(hours=12)
