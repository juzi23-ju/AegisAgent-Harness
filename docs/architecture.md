# 运行时架构

~~~mermaid
flowchart LR
  C[Client / SDK] --> API[FastAPI service]
  API --> I[Authentication and request validation]
  I --> D[Idempotency Key / atomic reservation]
  D --> S[(SQLite WAL: runs, events, leases)]
  D --> Q[Bounded queue and worker pool]
  Q --> R[Agent runner / model]
  R --> T[Tool contract and risk policy]
  T --> A[Approval and budget reservation]
  A --> E[Tool execution]
  E --> L[Effect ledger / reconciliation]
  L --> S
  R --> G[DAG checkpoints and lease fencing]
  G --> S
  S --> F[Persistent SSE cursor and shared reads]
  F --> C
~~~

- API 及流式事件：[service](../aegis_agent/service/)。
- 任务依赖、租约栅栏和断点：[dag](../aegis_agent/dag/)。
- 工具与安全边界：[security](../aegis_agent/security.py)。
- 可重现实验、假执行器及测试口径：[BENCHMARKS](../BENCHMARKS.md)。
- 副作用结果不明时停止重放，对账后恢复；不声称通用 exactly-once。
