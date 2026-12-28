<div align="center">
  <h1>AegisAgent Harness</h1>
  <p>面向工具调用的 Agent 执行服务，支持重复提交去重、写操作审批和事件断线续传。</p>
  <p><strong><a href="#两分钟本地演示">运行本地演示</a></strong></p>
</div>

在 Apache-2.0 的 LightAgent 基础上扩展可靠执行、安全治理、任务恢复与运行时调度。上游项目与维护者归属见 NOTICE；本项目非上游官方发行。

## 本地基准测试

- **并发执行**。使用固定等待 5 ms 的模拟执行器，20～500 并发五档各测三轮，2,610 次独立提交全部成功。500 并发下，批次完成吞吐量中位数为 495 次/秒，P99 延迟中位数为 995 ms。
- **双进程幂等**。两个进程共享 SQLite，三组共提交 300 次。预期执行 152 次，实际执行 152 次，无重复或遗漏。
- **断线续传**。在 10 和 25 个 ASGI 客户端的重连测试中，携带 `Last-Event-ID` 后累计重复事件从 945 条降至 0，35 个订阅全部恢复。

- **固定线程池补测**。36 批、9,600 次模拟任务全部成功；500 并发 / 16 工作线程时，完成吞吐量中位数约 545 次/秒、P99 908 ms。另有固定运行上限探索、HTTP 回环、DAG 及故障恢复对照，详见基准报告。

### 同一任务订阅与幂等对照

| 指标 | 对照组 | 实验组 |
| --- | ---: | ---: |
| 首 Token 传输延迟中位数 | 43.61 ms | **6.73 ms**（降低 84.6%） |
| Token 流每次运行的事件查询数 | 1,009 | **45**（减少 95.5%） |
| 500 次提交中的重复副作用 | 480 次 | **0 次** |

SSE 实验使用 32 个客户端订阅同一任务，比较首 Token 立即提交和共享读取同时关闭与开启的效果。延迟不含模型推理。另测 32 个客户端各订阅独立任务时，共享读取未减少查询次数。幂等实验分 20 轮，每轮并发提交 25 次，比较独立键与轮内共用键。

[查看实验条件、逐轮数据和复测方法](BENCHMARKS.md) · [运行时架构图](docs/architecture.md)

## 两分钟本地演示

```bash
python -m pip install -e ".[api]"
python scripts/reliability_demo.py
```

演示使用临时 SQLite、回环 HTTP 和内置模拟模型，无需模型 API Key。同键提交两次得到同一个 Run。事件流收到审批待办后主动断开，此时计数器为 0。重复批准后用 `Last-Event-ID` 重连，能收到后续事件和终态，计数器为 1。

复现进程退出窗口时，工具先在独立 SQLite 库提交一条凭证，再立即退出进程。恢复方确认进程退出后将预留标记为 `unknown`，验证重放被阻止，然后读取已提交凭证并对账，最终从缓存返回结果。

```bash
python -m pip install pytest
python -m pytest -q tests/test_ledger_recovery.py -k process_exits_following_external_commit
```

## 启动本地控制台

安装上述依赖后，在仓库根目录运行以下命令。

```bash
python scripts/serve_console.py
```

打开 [本地控制台](http://127.0.0.1:8010/)，配置模型并创建 Agent。服务默认只监听本机，数据保存在 `data/harness-8010.db`。可用 `--port` 和 `--db` 覆盖默认值。模型密钥请留在本机，环境变量见 [.env.example](.env.example)。

也可运行 `docker compose up --build -d`，访问 [容器控制台](http://127.0.0.1:8000/)。运行数据保存在独立的 Docker 卷 `harness-data`，与本机数据库分开。运行 `docker compose down` 停止服务并保留数据。

## 代码导航

| 目录 | 用途 |
| --- | --- |
| [aegis_agent](aegis_agent/) | Python SDK，入口为 `from aegis_agent import AegisAgent` |
| [service](aegis_agent/service/) | HTTP 接口、控制台、执行记录、审批与 SSE 事件 |
| [dag](aegis_agent/dag/) | 任务依赖、调度、产物和验证 |
| [backends](aegis_agent/backends/) | 模型与工作进程适配 |
| [example](example/) | SDK 和连接器示例 |
| [skills](skills/) | 控制台可加载的技能 |
| [scripts](scripts/) | 启动、冒烟测试、指标采集和基准实验 |
| [tests](tests/) | 单元、集成和浏览器测试 |

## 验证与指标

运行 `python scripts/run_metrics.py --out metrics-report.json` 生成本地报告，再刷新控制台指标页。报告会读取 [受控实验记录](docs/experiments/)，这些历史数据不能代表当前部署的吞吐量。

Windows 可运行 `./scripts/test.ps1` 执行本地测试。浏览器测试需要 Playwright 和 Chromium，研究扩展测试需要单独安装扩展。

## 许可

[Apache-2.0](LICENSE) · [第三方声明](NOTICE)

## 发布说明

此发布版来自冻结源码 b0a5ada。开发历史和内部协作明细保存在私有档案；公开的协作统计仅为观察记录，不是对照效率实验。核心技术实验、逐轮指标与复测脚本保留。旧提交标识仅作为实验来源记录，不是本发布仓库的可访问提交。

MCP 示例配置须从仓库根目录运行，默认禁用；接入外部服务前自行配置授权。不要提交实际凭据。
