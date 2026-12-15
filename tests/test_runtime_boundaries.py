from types import SimpleNamespace

import pytest

from pureharness.agent import Agent
from pureharness.benchmark import context_ablation_configs
from pureharness.coding_tools import create_coding_tools
from pureharness.context import ContextBudget, ContextLimits, TokenBudgetContextBuilder
from pureharness.deepseek_model import DeepSeekModel
from pureharness.execution import CommandResult, local_process_environment
from pureharness.messages import Message, ToolCall, ToolResult
from pureharness.model import MalformedModelOutputError
from pureharness.observability import event_to_wire
from pureharness.run_record import RunRecord
from pureharness.session import Session
from pureharness.session_store import JsonlSessionStore
from pureharness.task_state import TaskStateReducer, render_task_state
from pureharness.tool_executor import ToolExecutor
from pureharness.tool_result_projection import DeterministicToolResultProjector
from pureharness.tools import Tool, ToolRegistry
from pureharness.workspace_discipline import WorkspaceDiscipline


class Script:
    def __init__(self, *steps):
        self.steps = iter(steps)
        self.requests = []

    def generate(self, messages, tools):
        self.requests.append(messages)
        step = next(self.steps)
        if isinstance(step, BaseException):
            raise step
        return step


def done():
    return Message("assistant", "done")


def registry(effects):
    tools = ToolRegistry()
    tools.register(Tool("act", "counter", {}, lambda: effects.append(1)))
    return tools


@pytest.mark.parametrize("same_step", [True, False])
def test_duplicate_ids_rejected_before_effects_and_history_reusable(same_step):
    effects = []
    call = ToolCall("act", {}, "id")
    steps = [[call, call]] if same_step else [[call], [call]]
    agent = Agent(Script(*steps, done()), tools=registry(effects), max_model_retries=0)
    with pytest.raises(MalformedModelOutputError):
        agent.run("test")
    assert len(effects) == (0 if same_step else 1)
    assert agent.last_run_record.end_reason == "model_error"
    assert agent.run("again") == "done"


def test_only_closed_calls_survive_interrupt():
    effects = []
    tools = registry(effects)

    def interrupt():
        raise KeyboardInterrupt

    tools.register(Tool("interrupt", "stop", {}, interrupt))
    model = Script([ToolCall("act", {}, "a"), ToolCall("interrupt", {}, "b")], done())
    agent = Agent(model, tools=tools)
    with pytest.raises(KeyboardInterrupt):
        agent.run("test")
    assert len(agent.session.items) == 3
    assert agent.session.items[-1].call_id == "a"
    assert agent.run("next") == "done"
    assert effects == [1]


def test_policy_error_terminal_record():
    class Broken:
        max_rechecks = 1

        def assess(self, evidence):
            raise ValueError("policy failure")

    agent = Agent(Script(done()), completion_policy=Broken())
    with pytest.raises(ValueError, match="policy failure"):
        agent.run("test")
    record = RunRecord.from_json(agent.last_run_record.to_json())
    assert record.end_reason == "runtime_error"
    assert [e.type for e in agent.events].count("agent_failed") == 1


def test_input_snapshot_and_listener_isolation():
    class Mutating:
        def generate(self, messages, tools):
            messages[-1].content = "changed"
            return done()

    seen = []
    agent = Agent(Mutating(), listeners=[lambda e: e.data.clear(), seen.append])
    agent.run("original")
    assert seen[0].data == {"history_item_count": 0}
    assert agent.session.items[0].content == "original"
    session = Session([ToolCall("act", {"values": [1]})])
    session.snapshot()[0].arguments["values"].clear()
    assert session.items[0].arguments["values"] == [1]


def coding_agent(tmp_path, model):
    class Backend:
        def execute(self, argv, *, cwd, timeout):
            return CommandResult(1, "x" * 4000, "")

    tools = ToolRegistry()
    for tool in create_coding_tools(tmp_path, execution_backend=Backend()):
        tools.register(tool)
    return Agent(model, tool_executor=ToolExecutor(
        tools, precondition=WorkspaceDiscipline(tmp_path, require_visible_read=True),
    ))


def test_failed_verification_survives_projection_storage_and_compaction(tmp_path):
    args = {"purpose": "verification", "argv": ["check"]}
    agent = coding_agent(tmp_path, Script([ToolCall("run_command", args, "id")], done()))
    agent.run("test")
    store = JsonlSessionStore(tmp_path)
    store.save("test", agent.session)
    items = store.load("test").items
    record = RunRecord.from_json(agent.last_run_record.to_json())
    result = record.trace.steps[0].tool_result[0]
    assert result == items[-2]
    assert result.exit_code == 1 and not result.is_error
    assert "exit_code=1" in render_task_state(TaskStateReducer().reduce(items)).content
    compiled = TokenBudgetContextBuilder(ContextBudget(500)).compile(
        items + [Message("user", "q" * 800)]
    )
    assert "verification exit_code=1" in compiled.items[1].content


@pytest.mark.parametrize("size,same_step,allowed", [(14000, False, False), (8, True, False), (8, False, True)])
def test_whole_file_replacement_requires_delivery(tmp_path, size, same_step, allowed):
    target = tmp_path / "file"
    target.write_text("x" * size)
    read = ToolCall("read_file", {"path": "file"}, "r")
    write = ToolCall("write_file", {"path": "file", "content": "new"}, "w")
    steps = [[read, write]] if same_step else [[read], [write]]
    agent = coding_agent(tmp_path, Script(*steps, done()))
    agent.run("edit")
    assert target.read_text() == ("new" if allowed else "x" * size)


def test_incremental_context_matches_rebuild_and_avoids_reprojection():
    class Count(DeterministicToolResultProjector):
        calls = 0

        def project(self, result):
            self.calls += 1
            return super().project(result)

    projector = Count()
    items = [Message("user", "task")]
    for i in range(300):
        items.extend([ToolCall("act", {}, str(i)), ToolResult("act", "x" * 100, str(i))])
    builder = TokenBudgetContextBuilder(ContextBudget(8000), tool_result_projector=projector)
    model = Script([ToolCall("act", {}, "new")], done())
    agent = Agent(model, session=Session(items.copy()), context_builder=builder,
                  tools=registry([]), context_limits=ContextLimits(1500, 300))
    agent.run("again")
    assert projector.calls == 301
    for step, request in enumerate(model.requests):
        history = agent.session.items[:len(items) + 1 + 2 * step]
        assert request[0] == render_task_state(TaskStateReducer().reduce(history))
        built = [e for e in agent.events if e.type == "context_built"][step]
        assert request[1:] == builder.compile_bounded(
            history, built.data["available_history_tokens"]
        ).items


def test_constraint_retained_when_original_request_leaves_window():
    tools = ToolRegistry()
    tools.register(Tool("text", "text", {}, lambda: "x" * 4000))
    model = Script([ToolCall("text", {}, "1")], done())
    agent = Agent(model, tools=tools, context_builder=TokenBudgetContextBuilder(ContextBudget(1600)))
    agent.run("a" * 2750 + " CRITICAL " + "b" * 1450)
    assert all(any("CRITICAL" in getattr(m, "content", "") for m in req) for req in model.requests)


def test_command_environment_and_sdk_retries(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake")
    assert "DEEPSEEK_API_KEY" not in local_process_environment()
    options = {}
    response = SimpleNamespace(output=[], output_text="done", usage=SimpleNamespace(
        input_tokens=123, output_tokens=5, input_tokens_details=SimpleNamespace(cached_tokens=80),
    ))

    def client(**kwargs):
        options.update(kwargs)
        return SimpleNamespace(responses=SimpleNamespace(create=lambda **kw: response))

    monkeypatch.setattr("pureharness.deepseek_model.OpenAI", client)
    agent = Agent(DeepSeekModel())
    agent.run("hello")
    assert options["max_retries"] == 0
    event = next(e for e in agent.events if e.type == "model_completed")
    assert event_to_wire(event)["payload"]["cached_input_tokens"] == 80


def test_ablation_changes_one_feature_at_a_time():
    configs = context_ablation_configs()
    for left, right in zip(configs, configs[1:]):
        changed = {k for k in vars(left) if getattr(left, k) != getattr(right, k)}
        assert len(changed - {"config_id"}) == 1


def _summary_history():
    items = [Message("user", "old")]
    for i in range(20):
        items.extend([ToolCall("act", {}, str(i)), ToolResult("act", "raw" * 500, str(i))])
    return items


@pytest.mark.parametrize("failure,attempts", [(False, 2), (True, 2), (False, 1)])
def test_optional_semantic_summary_and_fallback(failure, attempts):
    from pureharness.runtime import ExecutionBudget
    from pureharness.semantic_summary import SummaryPolicy

    summary = Script(ValueError("failed") if failure else Message("assistant", "summary marker"))
    model = Script(done())
    original = _summary_history()
    agent = Agent(model, session=Session(original.copy()),
                  context_builder=TokenBudgetContextBuilder(ContextBudget(600)),
                  summary_policy=SummaryPolicy(summary),
                  execution_budget=ExecutionBudget(max_model_attempts=attempts))
    agent.run("new")
    assert agent.execution_usage.model_attempts == attempts
    assert agent.session.items[:-2] == original
    if attempts == 2:
        assert "raw" * 500 in summary.requests[0][1].content
    else:
        assert not summary.requests
    included = any("summary marker" in getattr(m, "content", "") for m in model.requests[0])
    assert included == (not failure and attempts == 2)
    built = next(e for e in agent.events if e.type == "context_built")
    assert built.data["estimated_history_tokens"] <= 600
    assert bool(built.data["summary_tokens"]) == included


def test_summary_checkpoint_is_run_scoped_and_reused():
    from pureharness.context import RunContext
    from pureharness.semantic_summary import RunSummary, SummaryPolicy

    history = _summary_history() + [Message("user", "new")]
    model = Script(Message("assistant", "earlier evidence"))
    summary = RunSummary(SummaryPolicy(model))
    context = RunContext(TokenBudgetContextBuilder(ContextBudget(600)))
    compiled = context.compile(history, 0)
    first = summary.augment(compiled, history, context, lambda: None, 8000)
    second = summary.augment(compiled, history, context, lambda: None, 8000)
    assert len(model.requests) == 1
    assert first == second
    assert first != compiled


def test_cache_layout_keeps_history_prefix():
    model = Script([ToolCall("act", {}, "id")], done())
    agent = Agent(model, tools=registry([]), state_after_history=True)
    agent.run("task")
    assert model.requests[1][0] == model.requests[0][0] == Message("user", "task")
    assert model.requests[1][-1].role == "system"
    assert model.requests[1][-1] != model.requests[0][-1]


def test_large_path_history_keeps_full_state_but_bounds_rendering():
    items = [Message("user", "task")]
    for i in range(500):
        items.extend([ToolCall("read_file", {"path": f"src/module_{i}.py"}, str(i)),
                      ToolResult("read_file", "x", str(i))])
    assert len(TaskStateReducer().reduce(items).files_read) == 500
    model = Script(done())
    agent = Agent(model, session=Session(items), context_limits=ContextLimits(2000, 300))
    assert agent.run("new") == "done"
    assert "468 earlier paths omitted" in model.requests[0][0].content


def test_cli_docker_mode_removes_jobs_and_passes_backend(tmp_path, monkeypatch):
    from pureharness import cli

    observed = []
    real = cli.create_coding_tools

    def capture(workspace, *, execution_backend):
        observed.append(execution_backend)
        return real(workspace, execution_backend=execution_backend)

    class Inspect:
        def generate(self, messages, tools):
            names = {t.name for t in tools}
            assert "run_command" in names
            assert names.isdisjoint({"start_process", "stop_process", "poll_process"})
            assert messages[-1].role == "system"
            return done()

    monkeypatch.setattr(cli, "create_coding_tools", capture)
    assert cli.main(
        ["run", "test", "--workspace", str(tmp_path), "--docker-commands",
         "--history-token-budget", "600", "--state-after-history", "--summary-model", "test"],
        model_factory=lambda name: Inspect(),
    ) == 0
    assert isinstance(observed[0], cli.DockerExecutionBackend)


def test_local_commands_omit_parent_credential(monkeypatch, tmp_path):
    import sys
    from pureharness.execution import LocalExecutionBackend

    monkeypatch.setenv("DEEPSEEK_API_KEY", "dummy")
    result = LocalExecutionBackend().execute(
        [sys.executable, "-c", "import os; print('DEEPSEEK_API_KEY' in os.environ)"],
        cwd=tmp_path, timeout=5,
    )
    assert result.stdout.strip() == "False"


def test_optional_stagnation_ratio_allows_novelty_but_vetoes_changed_results():
    from pureharness.stagnation import StagnationEvaluator, StagnationObservation, StagnationStep

    def step(i, name, value):
        return StagnationStep(i, (StagnationObservation(name, value, False),), 0, 0)

    steps = [step(0, "a", "x"), step(1, "a", "x"), step(2, "b", "y")]
    assert not StagnationEvaluator(window_size=2).evaluate(steps).detected
    relaxed = StagnationEvaluator(window_size=2, min_unchanged_ratio=0.5)
    assert relaxed.evaluate(steps).detected
    assert not relaxed.evaluate([*steps[:2], step(2, "a", "changed")]).detected
    with pytest.raises(ValueError):
        StagnationEvaluator(min_unchanged_ratio=0)


@pytest.mark.parametrize("limit", [2, 3])
def test_summary_leaves_room_for_work_and_reserved_answer(limit):
    from pureharness.completion import FreshVerificationPolicy
    from pureharness.model import RecoverableModelError
    from pureharness.runtime import ExecutionBudget
    from pureharness.semantic_summary import SummaryPolicy

    summary = Script(Message("assistant", "summary"))
    agent = Agent(
        Script(RecoverableModelError("once"), done()),
        session=Session(_summary_history()), tools=registry([]),
        context_builder=TokenBudgetContextBuilder(ContextBudget(600)),
        summary_policy=SummaryPolicy(summary),
        completion_policy=FreshVerificationPolicy(),
        execution_budget=ExecutionBudget(max_model_attempts=limit),
    )
    assert agent.run("new") == "done"
    assert len(summary.requests) == limit - 2
    assert agent.execution_usage.model_attempts == limit
    assert agent.last_run_record.model_invocations[0].selector_strategy == "FinalAnswer"


def test_optional_summary_cannot_overflow_an_exact_fit_request():
    from pureharness.semantic_summary import SummaryPolicy

    def run(capacity, policy=None):
        tools = ToolRegistry()
        # Leave ample provider capacity for the separate summary input.
        tools.register(Tool("act", "x" * 32000, {}, lambda: None))
        agent = Agent(
            Script(done()), tools=tools, session=Session(_summary_history()),
            context_builder=TokenBudgetContextBuilder(ContextBudget(600)),
            summary_policy=policy, context_limits=ContextLimits(capacity + 1, 1),
        )
        agent.run("new")
        built = next(e.data for e in agent.events if e.type == "context_built")
        return agent.model.requests[0], built

    original, baseline = run(20000)
    capacity = baseline["estimated_request_tokens"]
    summary = Script(Message("assistant", "x" * 320))
    request, event = run(capacity, SummaryPolicy(summary))
    assert event["estimated_request_tokens"] == capacity
    assert event["summary_tokens"] == 0
    assert request == original
