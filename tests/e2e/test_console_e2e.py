"""Real-browser E2E tests for the AegisAgent console core flows.

Every action and assertion goes through the real UI (clicks, form inputs, and
visible page text); a local loopback fake OpenAI-compatible server is the only
model backend, so no real key, quota, or external network is used.
"""

from __future__ import annotations

import re

import pytest

pytest.importorskip(
    "playwright.sync_api",
    reason="Playwright is not installed; install the e2e extra to run tests/e2e",
)

from playwright.sync_api import expect  # noqa: E402

NAV_LABELS = [
    "执行工作台",
    "Agent 管理",
    "模型连接",
    "工具与 Skills",
    "MCP 集成",
    "会话与检查点",
    "记忆空间",
    "工作流编排",
    "评测中心",
    "审批中心",
    "观测与审计",
    "安全与预算",
    "能力地图",
]

MODEL_CONNECTION_NAME = "E2E 模型连接"
AGENT_NAME = "E2E 测试 Agent"
TASK_QUERY = "请回复 E2E 固定文本"
LOCAL_API_KEY = "sk-e2e-local-only"


def _open_console(page, service_url):
    page.goto(service_url + "/", wait_until="domcontentloaded")
    expect(page).to_have_title(re.compile(r"AegisAgent"))
    expect(page.locator("#connection")).to_have_text("● 服务已连接")


def _open_section(page, section, title):
    page.locator(f'#platform-nav button[data-section="{section}"]').click()
    expect(page.locator("#page-title")).to_have_text(title)
    expect(page.locator("#platform-view")).to_be_visible()


def _create_model_via_ui(page, *, base_url, model_name, name=MODEL_CONNECTION_NAME):
    _open_section(page, "models", "模型连接")
    page.locator("#platform-view .platform-toolbar button.primary").click()
    expect(page.locator("#editor-dialog")).to_be_visible()
    page.fill("#field-name", name)
    page.fill("#field-model", model_name)
    page.fill("#field-base_url", base_url)
    page.fill("#field-api_key", LOCAL_API_KEY)
    page.locator("#editor-submit").click()
    expect(page.locator("#editor-dialog")).to_be_hidden()
    card = page.locator("#platform-view .feature-card").filter(has_text=name)
    expect(card).to_be_visible()
    expect(card).to_contain_text(model_name)
    expect(card).to_contain_text(base_url)
    expect(card).to_contain_text("密钥已配置")
    return card


def _create_agent_via_ui(page, *, model_name, agent_name=AGENT_NAME):
    _open_section(page, "agents", "Agent 管理")
    page.locator("#platform-view .platform-toolbar button.primary").click()
    expect(page.locator("#editor-dialog")).to_be_visible()
    page.fill("#field-name", agent_name)
    page.select_option("#field-model_id", label=model_name)
    page.fill("#field-instructions", "这是 E2E 浏览器测试 Agent。")
    page.locator("#editor-submit").click()
    expect(page.locator("#editor-dialog")).to_be_hidden()
    card = page.locator("#platform-view .feature-card").filter(has_text=agent_name)
    expect(card).to_be_visible()
    expect(card).to_contain_text(model_name)
    expect(card.locator("button", has_text="启动任务")).to_be_enabled()
    return card


def test_console_opens_with_title_and_13_navigation_items(page, console_service):
    _open_console(page, console_service["url"])
    expect(page.locator("#page-title")).to_have_text("执行工作台")

    nav_items = page.locator("#nav-runs, #platform-nav [data-section]")
    expect(nav_items).to_have_count(13)
    for index in range(13):
        expect(nav_items.nth(index)).to_be_visible()

    rail_text = page.locator(".rail").inner_text()
    for label in NAV_LABELS:
        assert label in rail_text, f"左侧导航缺少「{label}」"


def test_model_connection_create_and_test_via_ui(page, console_service, fake_model):
    _open_console(page, console_service["url"])
    card = _create_model_via_ui(
        page,
        base_url=fake_model.base_url,
        model_name=fake_model.model_name,
    )
    assert LOCAL_API_KEY not in page.content(), "API Key 不应出现在页面内容中"

    card.locator("button", has_text="测试连接").click()
    status = card.locator(".test-status .test-pill.ok")
    expect(status).to_be_visible()
    expect(status).to_contain_text("连接正常 · 模型可用")
    expect(page.locator("#notice")).to_contain_text(
        f"模型连接「{MODEL_CONNECTION_NAME}」：连接正常 · 模型可用"
    )
    expect(card).to_be_visible()
    expect(card).to_contain_text(fake_model.model_name)
    assert fake_model.model_requests, "测试连接必须真实请求假模型 GET /v1/models"
    assert (
        fake_model.model_requests[-1]["headers"].get("Authorization")
        == f"Bearer {LOCAL_API_KEY}"
    )


@pytest.fixture
def model_key_environment(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "browser-test-credential")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "browser-test-dashscope-credential")


def test_environment_model_key_picker(page, model_key_environment, console_service):
    _open_console(page, console_service["url"])
    _open_section(page, "models", "模型连接")
    page.locator("#platform-view .platform-toolbar button.primary").click()
    page.fill("#field-name", "环境变量模型")
    page.fill("#field-model", "demo")
    page.select_option("#field-api_key_source", "env")
    expect(page.locator("#field-api_key")).to_be_hidden()
    page.select_option("#field-api_key_env", "OPENROUTER_API_KEY")
    expect(page.locator("#field-base_url")).to_have_value("https://openrouter.ai/api/v1")
    page.select_option("#field-api_key_env", "DASHSCOPE_API_KEY")
    expect(page.locator("#field-base_url")).to_have_value("https://dashscope.aliyuncs.com/compatible-mode/v1")
    page.locator("#editor-submit").click()
    expect(page.locator("#editor-dialog")).to_be_hidden()
    expect(page.locator("#platform-view .feature-card").filter(has_text="环境变量模型")).to_contain_text("DASHSCOPE_API_KEY")


def test_agent_create_and_bind_model_via_ui(page, console_service, fake_model):
    _open_console(page, console_service["url"])
    _create_model_via_ui(
        page,
        base_url=fake_model.base_url,
        model_name=fake_model.model_name,
    )
    card = _create_agent_via_ui(page, model_name=MODEL_CONNECTION_NAME)
    expect(card).to_be_visible()
    expect(card).to_contain_text(MODEL_CONNECTION_NAME)
    assert "未绑定模型" not in card.inner_text()
    expect(card.locator("button", has_text="启动任务")).to_be_enabled()
    card.get_by_role("button", name="编辑").click()
    tool_picker = page.locator(".option-picker").filter(has_text="工具（可选")
    tool = tool_picker.get_by_role("checkbox", name="安全表达式 safe_expression")
    expect(tool).to_be_hidden()
    tool_picker.locator("summary").click()
    expect(tool).not_to_be_checked()
    tool.check()
    expect(tool_picker.locator("summary")).to_contain_text("已选 1 项")
    page.locator("#editor-submit").click()
    expect(page.locator("#editor-dialog")).to_be_hidden()
    card.get_by_role("button", name="编辑").click()
    tool_picker.locator("summary").click()
    expect(tool).to_be_checked()


def test_execution_workbench_submit_task_shows_succeeded_and_reply(
    page, console_service, fake_model
):
    _open_console(page, console_service["url"])
    _create_model_via_ui(
        page,
        base_url=fake_model.base_url,
        model_name=fake_model.model_name,
    )
    _create_agent_via_ui(page, model_name=MODEL_CONNECTION_NAME)

    page.locator("#nav-runs").click()
    expect(page.locator("#page-title")).to_have_text("执行工作台")
    page.locator("#new-run").click()
    expect(page.locator("#create-dialog")).to_be_visible()
    page.select_option("#launch-agent", label=AGENT_NAME)
    page.fill("#task-input", TASK_QUERY)
    expect(page.locator("#submit-run")).to_be_enabled()
    page.locator("#submit-run").click()
    expect(page.locator("#create-dialog")).to_be_hidden()

    expect(page.locator("#run-input")).to_have_text(TASK_QUERY)
    expect(page.locator("#meta-status")).to_contain_text("已完成")
    expect(page.locator("#stream-state")).to_contain_text("事件记录已同步")

    events = page.locator("#events .event")
    expect(events.first).to_be_visible()
    assert events.count() >= 3
    succeeded_event = events.filter(has_text="run.succeeded")
    expect(succeeded_event).to_be_visible()
    succeeded_event.locator("details summary").click()
    expect(succeeded_event.locator("details pre")).to_be_visible()
    expect(succeeded_event.locator("details pre")).to_contain_text(fake_model.reply)

    page.locator("#tab-result").click()
    expect(page.locator("#result-view")).to_be_visible()
    expect(page.locator("#result")).to_contain_text(fake_model.reply)
    expect(page.locator("#raw-run")).to_contain_text(fake_model.reply)

    assert fake_model.chat_requests, "执行任务必须真实请求假模型 /v1/chat/completions"
    messages = fake_model.chat_requests[-1]["body"].get("messages", [])
    assert any(TASK_QUERY in str(message.get("content") or "") for message in messages)


def test_evaluation_metrics_and_approval_center_render(page, console_service):
    _open_console(page, console_service["url"])
    _open_section(page, "evaluations", "评测中心")
    expect(page.locator("#platform-view .platform-toolbar")).to_contain_text("新建评测")

    metrics = page.locator("#platform-metrics .quant-metrics")
    expect(metrics).to_be_visible()
    cards = metrics.locator(".quant-card")
    if cards.count() == 0:
        empty = metrics.locator(".quant-empty")
        expect(empty).to_be_visible()
        expect(empty).to_contain_text("尚未生成指标报告")
        expect(empty).to_contain_text("python scripts/run_metrics.py --out metrics-report.json")
    else:
        expect(cards).to_have_count(3)
        expect(metrics).to_contain_text("平台量化指标")
        expect(metrics.locator(".quant-generated")).to_be_visible()
        expect(metrics).to_contain_text("故障注入通过率")
        expect(metrics).to_contain_text("并发一致性")
        expect(metrics).to_contain_text("评测成功率")

    _open_section(page, "approvals", "审批中心")
    summary = page.locator("#platform-view .page-summary")
    expect(summary).to_be_visible()
    expect(summary).to_contain_text("待审批操作")
    approve_buttons = page.locator("#platform-view .feature-card button", has_text="批准")
    if approve_buttons.count():
        before_count = approve_buttons.count()
        pending_card = (
            page.locator("#platform-view .feature-card")
            .filter(has=page.locator("button", has_text="批准"))
            .first
        )
        pending_card.locator("button", has_text="批准").click()
        expect(approve_buttons).to_have_count(before_count - 1)
        expect(page.locator("#page-title")).to_have_text("审批中心")
    else:
        empty = page.locator("#platform-view .feature-card").filter(has_text="暂无待审批操作")
        expect(empty).to_be_visible()
        expect(empty).to_contain_text("当前没有等待人工确认的操作")
        expect(summary.locator("strong")).to_have_text("0")
