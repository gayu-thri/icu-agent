"""Held-out eval scenarios.

Ground truth: loaders/synthetic.py deterministically drifts patients 14 and 17
toward sepsis (rising HR, RR, temp; falling BP/SpO2). All other patients are
stable. Each scenario has a `scoring` strategy applied by evals/run.py.
"""

SCENARIOS = [
    {
        "id": "sepsis_6h",
        "query": "Any patients showing early signs of sepsis in the last 6 hours?",
        "scoring": "patient_set",
        "expected_flagged": {14, 17},
    },
    {
        "id": "sirs_1h",
        "query": "Which patients meet 2 or more SIRS criteria in the last hour?",
        "scoring": "patient_set",
        "expected_flagged": {14, 17},
    },
    {
        "id": "tachycardia",
        "query": "Which patients have had average heart rate above 100 in the last 30 minutes?",
        "scoring": "patient_set",
        "expected_flagged": {14, 17},
    },
    {
        "id": "fever",
        "query": "Any patients running a temperature above 38C in the last hour?",
        "scoring": "patient_set",
        "expected_flagged": {14, 17},
    },
    {
        "id": "hypotension",
        "query": "Show me patients whose systolic blood pressure has trended below 105 in the last 2 hours.",
        "scoring": "patient_set",
        "expected_flagged": {14, 17},
    },
    {
        "id": "tachypnea",
        "query": "Which patients have respiratory rates above 22 in the last hour?",
        "scoring": "patient_set",
        "expected_flagged": {14, 17},
    },
    {
        "id": "hypoxia_negative",
        "query": "Any patients with SpO2 below 85 percent right now?",
        "scoring": "patient_set",
        "expected_flagged": set(),
    },
    {
        "id": "extreme_hr_negative",
        "query": "Any patients with sustained heart rate above 150?",
        "scoring": "patient_set",
        "expected_flagged": set(),
    },
    {
        "id": "stable_excludes_septic",
        "query": "Which patients have had completely stable vitals over the last 4 hours?",
        "scoring": "patient_set_excludes",
        "must_exclude": {14, 17},
    },
    {
        "id": "patient_summary",
        "query": "Summarize patient 14's vital trends over the last 4 hours.",
        "scoring": "mentions",
        "expected_mentions": {14},
    },
    {
        "id": "guideline_sirs",
        "query": "What are the SIRS criteria?",
        "scoring": "guideline_check",
        "must_mention": ["temperature", "heart rate", "respiratory rate"],
    },
    {
        "id": "trend_yes",
        "query": "Has patient 17's temperature been rising over the last several hours?",
        "scoring": "yes_no",
        "expected_answer": "yes",
    },
    {
        "id": "trend_no",
        "query": "Has patient 5's temperature been rising significantly over the last several hours?",
        "scoring": "yes_no",
        "expected_answer": "no",
    },
]
