# Experiment 15 — Corruption-Matched Privilege (node 1)

Fine-tune the fused graph teacher on degraded IR (E30-deg), feed it the student's exact
corruption draw plus clean RGB, and distil its soft labels into a stock IR-only YOLO.
See `NOTES.md`, `prereg/DECISION_RULES.md`, `STATUS.md`.
