# Retry and queue-backpressure short experiments (2026-12-28)

Runtime revision 5a8b61b. Windows 11 / Python 3.12.16 / SQLite 3.54.1; synthetic read-only tool, simulated runs, no external model calls or production database reads/writes. Original tests passed: 36 (17 fault scenario types, 23 recorded trials all conformed to expected behavior, including expected refusal/abort). Duplicate side effects and automatic retries after Unknown: 0.

## Retry
Real AsyncToolDispatcher with synthetic read-only tool, max_retries=2, fixed 1ms requested delay without jitter, 30 runs each.

|Injected consecutive failures|Successes|Attempts|P50 ms|P95 ms|
|---:|---:|---:|---:|---:|
|0|30/30|1|0.019|0.109|
|1|30/30|2|15.56|16.16|
|2|30/30|3|31.02|33.64|
|3|0/30 (expected stop)|3|31.22|32.06|

Actual elapsed includes Windows timer scheduling; not a production network latency estimate. Expected failures after exhausting retry budget are not successes.

## Queue
Three rounds: two fixed blocking workers, active limit100, bounded queue8, then 30 concurrent distinct submissions. Each round accepted8, rejected22 for queue limit. Rejected keys were not persisted; duplicate accepted key was reused when queue was full. After release, all accepted tasks finished; then retry rejected original keys one by one: 66/66 recovered, zero repeated execution (96 unique actual tasks including six initial blocking tasks).
Drain median11.00ms (10.66–11.11ms); rejected submit P95 4.30–4.63ms. This measures release of a controlled gate through terminal-state checks, not sustained throughput or real model latency.

## Database
Earlier single-pass exploratory database results are included in raw JSON; they led to the owner/created_at index. Use the later [controlled index comparison](../owner-history-index-20261228/README.md) for the shipped optimization, not the exploratory result. The earlier SQLITE_CANTOPEN was specific to temporary-file conditions.

## Evidence and reproduction
- [Raw retry, database exploration and queue results](xy-short-benchmarks.json)
- [Fault-scenario raw metrics](retry-fault-metrics.json)
- [Retry/backpressure reproduction recipe](retry-backpressure.py), adapted from executed script to use a new output directory (superseded database trial omitted).
- In project environment: `python -m pytest -q -s tests/test_retry_fault_injection.py tests/test_retry_integration.py`.
- From repo root: `python docs/experiments/retry-backpressure-20261228/retry-backpressure.py <new-output-directory>`.
