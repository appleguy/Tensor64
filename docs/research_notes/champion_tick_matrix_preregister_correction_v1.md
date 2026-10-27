# Champion matrix preregistration correction

**Registered:** {{dt}}. Written before calculating the matrix.

The preregistration in `champion_tick_matrix_preregister_v1.md` inverted the residency direction in prediction 2. Correct direction, using the task's streamed-head anchor and `t64cs_hybrid.py:791-793`:

- Resident rank-128 factors **add** the full 1,089,792 B payload to RDRAM live storage and remove that payload from per-token PI streaming.
- Streamed rank-128 factors **remove** the full factor payload from persistent RDRAM residency and add 1,089,792 B/token of PI traffic; their backing copy remains stored in the cartridge.
- This correction fixes the prediction before any matrix values are calculated. The original preregistration remains unchanged as the audit trail.
