# Tenant-scoped run history index (2026-12-28)

Base runtime: 5a8b61b, remote docs baseline 9148a70. Local Windows 11 / Python 3.12.16 / SQLite 3.54.1 with synthetic 10,000 completed runs, single owner. No external model calls, no production data. Query uses actual SQLiteRunStore.list_recent_runs, indexed variant adds (owner, created_at), baseline drops that index in isolated copy. Three paired rounds in alternating order, 100 reads per operation per round, median of per-round P95 values.

| metric | without index | with index | change |
|---|---:|---:|---:|
| Recent 100, P95 ms | 13.1231 | 0.6723 | -94.88% |
| Deep page (offset 9900, 100), P95 ms | 28.4053 | 0.9455 | -96.67% |
| 500 create/claim/succeed lifecycles, median s | 0.6875 | 0.7381 | +7.36% |
| 500-row closed database median bytes | 684032 | 716800 | +4.79% |

Both variants succeed on all 300 deep reads when a usable temp directory is explicitly set. Earlier default sandbox configuration produced SQLITE_CANTOPEN during deep pagination. Query plan used owner/idempotency index plus TEMP B-TREE before; after, owner/created_at index and no temporary sort. The earlier error was environment-dependent, not a general SQLite data corruption. No real workload/production QPS claim. Read evidence does not guarantee performance across all tenants, storage, cache states or future database scales.

Local RED: 2 newly added tests fail as expected, missing index and temp sort. GREEN on isolated source: 22 passed (history index, cold start, auth limits, service runs). Additional test validates migration on reopen and preserves tenant filtering, newest-first rowid tie order, and idempotency.

Raw [index-comparison.json](index-comparison.json); reproduction [compare.py](compare.py) run from repo root on patched source with a new, writable output directory: python docs/experiments/owner-history-index-20261228/compare.py <new-output-directory>. Reproducer adapted from the executed test to seed its own synthetic data rather than copy pre-existing synthetic DB. It never uses a real database.
