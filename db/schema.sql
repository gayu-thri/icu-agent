CREATE TABLE IF NOT EXISTS patients (
    patient_id INTEGER PRIMARY KEY,
    name TEXT,
    age INTEGER,
    gender TEXT,
    admission_reason TEXT,
    source TEXT  -- 'synthetic' | 'physionet_sepsis_2019' | 'mimic_iv_demo'
);

CREATE TABLE IF NOT EXISTS vitals (
    timestamp TIMESTAMP NOT NULL,
    patient_id INTEGER NOT NULL,
    heart_rate DOUBLE,
    spo2 DOUBLE,
    bp_systolic DOUBLE,
    bp_diastolic DOUBLE,
    temperature DOUBLE,
    respiratory_rate DOUBLE,
    sepsis_label INTEGER  -- 0/1 when ground-truth available, NULL otherwise
);

CREATE INDEX IF NOT EXISTS idx_vitals_patient_time ON vitals(patient_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_vitals_time ON vitals(timestamp);
CREATE INDEX IF NOT EXISTS idx_vitals_sepsis ON vitals(sepsis_label);
