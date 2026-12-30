# Analytical SQL

`point_in_time_features.sql` materializes leakage-free features in DuckDB.

Window definitions:

- Rolling velocity: prior 1 hour, 6 hours, and 24 hours of **count** and **amount** for the same `user_id`.
- User baseline: expanding mean, sample standard deviation, and count of amounts strictly before the current row.
- Amount z-score versus that historical baseline.
- Seconds since the previous transaction for the same user.

The join predicate requires `history.event_ts < current.event_ts`, with `tx_id` as a deterministic tie-breaker. The current row is never included in its own features.
