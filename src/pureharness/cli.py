import argparse
import os
import sys

from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

from pureharness.approval import ApprovalHandler
from pureharness.agent import Agent
from pureharness.benchmark import (
    BenchmarkConfig,
    BenchmarkRunner,
    BenchmarkTask,
    default_benchmark_configs,
    load_benchmark_tasks,
)
from pureharness.coding_tools import create_coding_tools
from pureharness.coding_working_set import coding_working_set
from pureharness.command_workspace import CommandWorkspaceTracker
from pureharness.completion import FreshVerificationPolicy, default_coding_completion_policy
from pureharness.context import (
    ContextBudget,
    ContextBuilder,
    ContextLimits,
    TokenBudgetContextBuilder,
    WorkingSetContextBuilder,
)
from pureharness.deepseek_model import DeepSeekModel
from pureharness.events import AgentEvent
from pureharness.evaluation.repetition import inspect_repetition
from pureharness.execution import DockerExecutionBackend
from pureharness.semantic_summary import SummaryPolicy
from pureharness.experiment import (
    ExperimentRunner,
    summarize_experiment,
    write_experiment_results,
)
from pureharness.model import Model, ModelError
from pureharness.interactive import CommandResult, InteractiveCommands
from pureharness.interactive_input import create_interactive_input
from pureharness.observability import (
    JsonlEventRenderer,
    dumps_wire,
    run_record_to_wire,
    session_summaries_to_wire,
)
from pureharness.run_record import (
    RunRecord,
    RunRecordSerializationError,
)
from pureharness.runtime import ExecutionBudget
from pureharness.session import Session
from pureharness.skills import default_coding_skills
from pureharness.session_store import (
    DurableSession,
    DurableSessionStore,
    JsonlDurableSessionStore,
    SessionStoreError,
)
from pureharness.terminal_approval import TerminalApprovalHandler
from pureharness.tool_executor import ToolExecutor
from pureharness.tools import ToolRegistry
from pureharness.workspace_discipline import WorkspaceDiscipline


DEFAULT_MODEL = "deepseek-v4-flash"
OutputFunction = Callable[[str], None]
InputFunction = Callable[[str], str]
ModelFactory = Callable[[str], Model]


class CLIError(RuntimeError):
    """Raised when CLI setup or local evidence handling fails."""


def _positive_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "must be a positive integer"
        ) from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(
            "must be a positive integer"
        )
    return parsed


def _add_context_limit_arguments(
    parser: argparse.ArgumentParser,
    *,
    suppress_defaults: bool = False,
) -> None:
    default = argparse.SUPPRESS if suppress_defaults else None
    parser.add_argument(
        "--context-window-tokens",
        type=_positive_integer,
        default=default,
        help="Explicit model context-window capacity in tokens.",
    )
    parser.add_argument(
        "--reserved-output-tokens",
        type=_positive_integer,
        default=default,
        help="Tokens reserved for model output within the context window.",
    )


def _context_limits_from_arguments(
    arguments: argparse.Namespace,
) -> ContextLimits | None:
    context_window_tokens = getattr(
        arguments,
        "context_window_tokens",
        None,
    )
    reserved_output_tokens = getattr(
        arguments,
        "reserved_output_tokens",
        None,
    )
    if context_window_tokens is None and reserved_output_tokens is None:
        return None
    if context_window_tokens is None or reserved_output_tokens is None:
        raise CLIError(
            "--context-window-tokens and --reserved-output-tokens "
            "must be provided together"
        )
    try:
        return ContextLimits(
            context_window_tokens=context_window_tokens,
            reserved_output_tokens=reserved_output_tokens,
        )
    except ValueError as exc:
        raise CLIError(str(exc)) from exc


def _add_execution_budget_arguments(
    parser: argparse.ArgumentParser,
    *,
    suppress_defaults: bool = False,
) -> None:
    default = argparse.SUPPRESS if suppress_defaults else None
    parser.add_argument(
        "--max-model-attempts",
        type=_positive_integer,
        default=default,
        help="Maximum physical model attempts per run.",
    )
    parser.add_argument(
        "--max-tool-calls",
        type=_positive_integer,
        default=default,
        help="Maximum dispatched tool calls per run.",
    )


def _execution_budget_from_arguments(
    arguments: argparse.Namespace,
) -> ExecutionBudget | None:
    max_model_attempts = getattr(
        arguments,
        "max_model_attempts",
        None,
    )
    max_tool_calls = getattr(arguments, "max_tool_calls", None)
    if max_model_attempts is None and max_tool_calls is None:
        return None
    try:
        return ExecutionBudget(
            max_model_attempts=max_model_attempts,
            max_tool_calls=max_tool_calls,
        )
    except ValueError as exc:
        raise CLIError(str(exc)) from exc


class PlainTerminalRenderer:
    """Render a compact event stream without controlling Agent execution."""

    def __init__(self, output: OutputFunction) -> None:
        self.output = output

    def __call__(self, event: AgentEvent) -> None:
        data = event.data
        if event.type == "model_started":
            self.output(
                "[model] request "
                f"(tools={data.get('exposed_tool_count', 0)})"
            )
        elif event.type == "model_retrying":
            self.output(
                "[model] retrying "
                f"(attempt={data['attempt']}/{data['max_attempts']})"
            )
        elif event.type == "tool_started":
            self.output(f"[tool] {data['name']}")
        elif event.type == "command_workspace_observed":
            self.output(
                f"[workspace] {data['outcome']} created={data['created_count']} "
                f"modified={data['modified_count']} deleted={data['deleted_count']} "
                f"unknown={data['unknown_count']}"
            )
        elif event.type == "tool_completed":
            status = "error" if data["is_error"] else "ok"
            self.output(f"[tool] {data['name']} ({status})")
        elif event.type == "context_build_failed":
            self.output("[context] build failed")
        elif event.type == "model_failed":
            self.output("[model] request failed")
        elif event.type == "agent_failed":
            self.output(f"[agent] failed: {data['reason']}")
        elif event.type == "agent_interrupted":
            self.output("[agent] interrupted")
        elif event.type == "approval_requested":
            self.output(f"[approval] requested: {data['name']}")
        elif event.type == "approval_granted":
            self.output(f"[approval] granted: {data['name']}")
        elif event.type == "approval_denied":
            self.output(f"[approval] denied: {data['name']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pureharness",
        description=(
            "A small, transparent CLI harness for long-horizon, "
            "tool-using agents."
        ),
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd(),
        help="Workspace for interactive mode (default: current directory).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"DeepSeek model name (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--record-dir",
        type=Path,
        help="Write one RunRecord JSON file per interactive turn.",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Force plain human rendering in interactive mode.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed Rich human events in interactive mode.",
    )
    parser.add_argument(
        "--locale",
        choices=("en", "zh-CN"),
        default="en",
        help="Rich interactive terminal locale (default: en).",
    )
    parser.add_argument(
        "--continue",
        action="store_true",
        dest="continue_session",
        help="Resume the newest saved session for the selected workspace.",
    )
    _add_context_limit_arguments(parser)
    _add_execution_budget_arguments(parser)
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser(
        "run",
        help="Run one task without entering interactive mode.",
    )
    run_parser.add_argument("prompt")
    run_parser.add_argument(
        "--track-workspace-changes", action="store_true",
        help="Scan workspace files before and after run_command and report change counts.",
    )
    run_parser.add_argument(
        "--docker-commands", action="store_true",
        help="Run command and Git tools in Docker and omit background process tools.",
    )
    run_parser.add_argument(
        "--working-set", action="store_true",
        help="Prioritize current file reads within --history-token-budget.",
    )
    run_parser.add_argument(
        "--summary-model", help="Opt in to sending dropped tool evidence to this model.",
    )
    run_parser.add_argument(
        "--state-after-history", action="store_true",
        help="Experiment with placing changing guidance after the history.",
    )
    run_parser.add_argument(
        "--verification-context", action="store_true",
        help="Show the latest marked check and its freshness in model requests when space permits.",
    )
    run_parser.add_argument(
        "--fresh-verification", action="store_true",
        help="Recheck edits once and reserve the final inference for an answer without tools.",
    )
    guidance = run_parser.add_mutually_exclusive_group()
    guidance.add_argument(
        "--recovery-advisory", action="store_true",
        help="Offer up to two phase-specific suggestions after repeated unchanged reads.",
    )
    guidance.add_argument(
        "--budget-advisory", action="store_true",
        help="Show remaining limits after two unchanged read-only steps.",
    )
    guidance.add_argument(
        "--stagnation-advisory",
        action="store_true",
        help="Enable bounded ephemeral guidance for observed stagnation.",
    )
    run_parser.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd(),
    )
    run_parser.add_argument("--model", default=DEFAULT_MODEL)
    run_parser.add_argument(
        "--max-steps",
        type=_positive_integer,
        default=10,
        help="Maximum Agent execution steps (default: 10).",
    )
    run_parser.add_argument(
        "--history-token-budget",
        type=_positive_integer,
        default=None,
        help="Maximum estimated history tokens retained for one-shot model context.",
    )
    _add_context_limit_arguments(
        run_parser,
        suppress_defaults=True,
    )
    _add_execution_budget_arguments(
        run_parser,
        suppress_defaults=True,
    )
    run_parser.add_argument(
        "--record",
        type=Path,
        help="Write the finalized RunRecord as JSON.",
    )
    run_parser.add_argument(
        "--output",
        dest="output_mode",
        choices=("human", "jsonl"),
        default="human",
        help="Render human text or a versioned JSONL event stream.",
    )

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect a serialized RunRecord JSON file.",
    )
    inspect_parser.add_argument("record", type=Path)
    inspect_format = inspect_parser.add_mutually_exclusive_group()
    inspect_format.add_argument(
        "--repetition", action="store_true",
        help="Emit offline coding repetition evidence as JSON.",
    )
    inspect_format.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Write the versioned RunRecord JSON document.",
    )

    sessions_parser = subparsers.add_parser(
        "sessions",
        help="List saved interactive sessions.",
    )
    sessions_parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Write a versioned JSON session summary.",
    )

    resume_parser = subparsers.add_parser(
        "resume",
        help="Resume a saved interactive session.",
    )
    resume_parser.add_argument("session_id")
    # Accept presentation flags on either side of the resume subcommand.
    resume_parser.add_argument(
        "--plain", action="store_true", default=argparse.SUPPRESS,
    )
    resume_parser.add_argument(
        "--verbose", action="store_true", default=argparse.SUPPRESS,
    )
    resume_parser.add_argument(
        "--locale", choices=("en", "zh-CN"), default=argparse.SUPPRESS,
    )

    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help="Run the controlled API-backed benchmark.",
    )
    benchmark_parser.add_argument(
        "--tasks-root",
        type=Path,
        default=Path("benchmarks/tasks"),
    )
    benchmark_parser.add_argument(
        "--task",
        action="append",
        dest="task_ids",
    )
    benchmark_parser.add_argument(
        "--config",
        action="append",
        dest="config_ids",
    )
    benchmark_parser.add_argument(
        "--repetitions",
        type=int,
        default=1,
    )
    benchmark_parser.add_argument("--model", default=DEFAULT_MODEL)
    benchmark_parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/experiment.jsonl"),
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    model_factory: ModelFactory | None = None,
    input_fn: InputFunction = input,
    output_fn: OutputFunction = print,
    error_fn: OutputFunction | None = None,
) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    if arguments.plain and arguments.verbose:
        parser.error("--plain and --verbose cannot be used together")
    if arguments.continue_session and arguments.command is not None:
        parser.error("--continue is only available in default interactive mode")
    factory = model_factory or _default_model_factory
    error_output = (
        error_fn
        if error_fn is not None
        else (_stderr_output if output_fn is print else output_fn)
    )
    jsonl_mode = (
        arguments.command == "run"
        and arguments.output_mode == "jsonl"
    )

    try:
        context_limits = _context_limits_from_arguments(arguments)
        execution_budget = _execution_budget_from_arguments(arguments)
        if arguments.command == "run":
            return _run_once(
                arguments,
                factory,
                output_fn,
                context_limits=context_limits,
                execution_budget=execution_budget,
            )
        if arguments.command == "inspect":
            return _inspect_record(
                arguments.record,
                output_fn,
                as_json=arguments.json_output,
                repetition=arguments.repetition,
            )
        if arguments.command == "benchmark":
            return _run_benchmark(arguments, factory, output_fn)
        durable_store = _create_durable_store()
        if arguments.command == "sessions":
            return _list_sessions(
                durable_store,
                output_fn,
                as_json=arguments.json_output,
            )
        if arguments.command == "resume" or arguments.continue_session:
            session_id = (
                arguments.session_id
                if arguments.command == "resume"
                else _latest_workspace_session(
                    durable_store, _resolve_workspace(arguments.workspace),
                )
            )
            state = _load_durable_session(
                durable_store,
                session_id,
            )
            return _run_interactive(
                workspace=state.workspace,
                model_name=state.model,
                record_dir=arguments.record_dir,
                model_factory=factory,
                input_fn=input_fn,
                output_fn=output_fn,
                durable_store=durable_store,
                durable_state=state,
                context_limits=context_limits,
                execution_budget=execution_budget,
                plain=arguments.plain,
                verbose=arguments.verbose,
                locale=arguments.locale,
            )
        return _run_interactive(
            workspace=arguments.workspace,
            model_name=arguments.model,
            record_dir=arguments.record_dir,
            model_factory=factory,
            input_fn=input_fn,
            output_fn=output_fn,
            durable_store=durable_store,
            context_limits=context_limits,
            execution_budget=execution_budget,
            plain=arguments.plain,
            verbose=arguments.verbose,
            locale=arguments.locale,
        )
    except KeyboardInterrupt:
        if not jsonl_mode:
            output_fn("Interrupted.")
        return 130
    except CLIError as exc:
        error_output(f"Error: {exc}")
        return 2
    except Exception as exc:
        error_output(f"Error: {type(exc).__name__}: {exc}")
        return 1


def _run_interactive(
    *,
    workspace: Path,
    model_name: str,
    record_dir: Path | None,
    model_factory: ModelFactory,
    input_fn: InputFunction,
    output_fn: OutputFunction,
    durable_store: DurableSessionStore,
    durable_state: DurableSession | None = None,
    context_limits: ContextLimits | None = None,
    execution_budget: ExecutionBudget | None = None,
    plain: bool = False,
    verbose: bool = False,
    locale: str = "en",
) -> int:
    resumed = durable_state is not None
    if durable_state is None:
        resolved_workspace = _resolve_workspace(workspace)
        now = _utc_now()
        durable_state = DurableSession(
            session_id=str(uuid4()),
            created_at=now,
            updated_at=now,
            workspace=resolved_workspace,
            model=model_name,
            session=Session(),
            run_records=[],
        )
        _save_durable_session(durable_store, durable_state)
    else:
        resolved_workspace = _resolve_session_workspace(
            durable_state.workspace
        )
        model_name = durable_state.model

    session_id = durable_state.session_id
    agent: Agent | None = None
    renderer = _select_interactive_renderer(
        output_fn, plain=plain, verbose=verbose, locale=locale,
    )
    input_fn = create_interactive_input(input_fn, output_fn)
    renderer_arguments = {}
    if isinstance(renderer, PlainTerminalRenderer):
        output_fn("PureHarness")
        if resumed:
            output_fn(f"Resumed session {session_id}")
        output_fn(f"Workspace: {resolved_workspace}")
        output_fn(f"Model: {model_name}")
        output_fn(f"Session ID: {session_id}")
        output_fn("Type /help for commands.")
        commands = InteractiveCommands(durable_state, output_fn)
        render_response = output_fn
    else:
        renderer.render_header(
            workspace=resolved_workspace, model=model_name,
            session_id=session_id, resumed=resumed,
        )
        output_fn = renderer.write
        render_response = renderer.render_response
        commands = InteractiveCommands(
            durable_state, output_fn, renderer.translate,
            compact=renderer.detail_level == "compact",
        )
        renderer_arguments = {"event_listener": renderer}

    while True:
        try:
            value = input_fn("You › ")
        except EOFError:
            _save_durable_session(durable_store, durable_state)
            output_fn("Goodbye.")
            return 0
        except KeyboardInterrupt:
            output_fn("Interrupted. Use /exit to leave.")
            continue

        prompt = value.strip()
        if not prompt:
            continue
        command_result = commands.handle(prompt)
        if command_result is CommandResult.EXIT:
            _save_durable_session(durable_store, durable_state)
            output_fn("Goodbye.")
            return 0
        if command_result is CommandResult.HANDLED:
            continue

        if agent is None:
            try:
                context_arguments = (
                    {"context_limits": context_limits}
                    if context_limits is not None
                    else {}
                )
                budget_arguments = (
                    {"execution_budget": execution_budget}
                    if execution_budget is not None
                    else {}
                )
                agent = _create_agent(
                    resolved_workspace,
                    model_factory(model_name),
                    session_id=session_id,
                    output_fn=output_fn,
                    session=durable_state.session,
                    approval_handler=TerminalApprovalHandler(
                        input_fn=input_fn,
                        output_fn=output_fn,
                    ),
                    **context_arguments,
                    **budget_arguments,
                    **renderer_arguments,
                )
            except CLIError as exc:
                output_fn(f"Error: {exc}")
                continue
            except Exception as exc:
                output_fn(
                    f"Run failed: {type(exc).__name__}: {exc}"
                )
                continue

        try:
            response = agent.run(prompt)
        except KeyboardInterrupt:
            output_fn("Run interrupted.")
            continue
        except Exception as exc:
            output_fn(f"Run failed: {type(exc).__name__}: {exc}")
        else:
            render_response(response)
        finally:
            record = agent.last_run_record
            if record is not None:
                durable_state.session = agent.session
                durable_state.run_records.append(record)
                durable_state.updated_at = _utc_now()
                _save_durable_session(
                    durable_store,
                    durable_state,
                )
            if record_dir is not None and record is not None:
                destination = (
                    record_dir
                    / f"{record.run_id}.json"
                )
                _write_run_record(
                    destination,
                    record,
                )
                output_fn(f"Run record: {destination}")
            if record is not None:
                commands.render_evaluation(record)


def _select_interactive_renderer(
    output_fn: OutputFunction,
    *,
    plain: bool,
    locale: str,
    verbose: bool = False,
):
    if not plain and output_fn is print and sys.stdout.isatty():
        try:
            from pureharness.rich_terminal import RichTerminalRenderer
        except ImportError:
            pass
        else:
            return RichTerminalRenderer(
                locale=locale, interactive=True,
                detail_level="verbose" if verbose else "compact",
            )
    return PlainTerminalRenderer(output_fn)


def _latest_workspace_session(store: DurableSessionStore, workspace: Path) -> str:
    try:
        matches = [
            summary for summary in store.list_sessions()
            if summary.workspace == workspace
        ]
    except SessionStoreError as exc:
        raise CLIError(str(exc)) from exc
    if not matches:
        raise CLIError(f"No saved session for workspace: {workspace}")
    return max(matches, key=lambda summary: summary.updated_at).session_id


def _create_durable_store() -> DurableSessionStore:
    configured_home = os.environ.get("PUREHARNESS_HOME")
    if configured_home is None:
        root = Path.home() / ".pureharness"
    elif not configured_home:
        raise CLIError("PUREHARNESS_HOME must not be empty")
    else:
        root = Path(configured_home).expanduser()

    try:
        root = root.resolve()
    except OSError as exc:
        raise CLIError(
            f"Could not resolve PureHarness home: {root}"
        ) from exc
    return JsonlDurableSessionStore(root / "sessions")


def _load_durable_session(
    store: DurableSessionStore,
    session_id: str,
) -> DurableSession:
    try:
        return store.load(session_id)
    except SessionStoreError as exc:
        raise CLIError(str(exc)) from exc


def _save_durable_session(
    store: DurableSessionStore,
    state: DurableSession,
) -> None:
    try:
        store.save(state)
    except SessionStoreError as exc:
        raise CLIError(str(exc)) from exc


def _list_sessions(
    store: DurableSessionStore,
    output_fn: OutputFunction,
    *,
    as_json: bool = False,
) -> int:
    try:
        summaries = store.list_sessions()
    except SessionStoreError as exc:
        raise CLIError(str(exc)) from exc

    if as_json:
        output_fn(dumps_wire(session_summaries_to_wire(summaries)))
        return 0

    if not summaries:
        output_fn("No saved sessions.")
        return 0

    output_fn("SESSION ID\tUPDATED (UTC)\tRUNS\tMODEL\tWORKSPACE")
    for summary in summaries:
        updated = summary.updated_at.astimezone(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        output_fn(
            f"{summary.session_id}\t{updated}\t"
            f"{summary.run_count}\t{summary.model}\t"
            f"{summary.workspace}"
        )
    return 0


def _resolve_session_workspace(path: Path) -> Path:
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise CLIError(
            f"session workspace no longer exists: {path}"
        ) from exc
    if not resolved.is_dir():
        raise CLIError(
            f"session workspace no longer exists: {path}"
        )
    return resolved


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _run_once(
    arguments: argparse.Namespace,
    model_factory: ModelFactory,
    output_fn: OutputFunction,
    *,
    context_limits: ContextLimits | None = None,
    execution_budget: ExecutionBudget | None = None,
) -> int:
    workspace = _resolve_workspace(arguments.workspace)
    jsonl_mode = arguments.output_mode == "jsonl"
    renderer = (
        JsonlEventRenderer(output_fn)
        if jsonl_mode
        else PlainTerminalRenderer(output_fn)
    )
    context_arguments = (
        {"context_limits": context_limits}
        if context_limits is not None
        else {}
    )
    if arguments.working_set:
        if arguments.history_token_budget is None:
            raise CLIError("--working-set requires --history-token-budget")
        context_arguments["context_builder"] = WorkingSetContextBuilder(
            ContextBudget(arguments.history_token_budget), coding_working_set
        )
    elif arguments.history_token_budget is not None:
        context_arguments["context_builder"] = TokenBudgetContextBuilder(
            ContextBudget(max_estimated_tokens=arguments.history_token_budget)
        )
    budget_arguments = (
        {"execution_budget": execution_budget}
        if execution_budget is not None
        else {}
    )
    if arguments.summary_model:
        if not context_limits and not arguments.history_token_budget:
            raise CLIError("--summary-model needs a history budget or context limits")
        context_arguments["summary_policy"] = SummaryPolicy(model_factory(arguments.summary_model))
    if arguments.verification_context:
        context_arguments["verification_context"] = True
    if arguments.fresh_verification:
        context_arguments["fresh_verification"] = True
    if arguments.recovery_advisory:
        context_arguments["recovery_advisory"] = True
    if arguments.budget_advisory:
        context_arguments["budget_advisory"] = True
    if arguments.state_after_history:
        context_arguments["state_after_history"] = True
    if arguments.track_workspace_changes:
        context_arguments["workspace_tracker"] = CommandWorkspaceTracker()
    if arguments.docker_commands:
        context_arguments["docker_commands"] = True
    agent = _create_agent(
        workspace,
        model_factory(arguments.model),
        session_id=str(uuid4()),
        output_fn=output_fn,
        event_listener=renderer,
        max_steps=arguments.max_steps,
        **({"stagnation_advisory": True} if arguments.stagnation_advisory else {}),
        **context_arguments,
        **budget_arguments,
    )
    exit_code = 0
    try:
        response = agent.run(arguments.prompt)
    except Exception as exc:
        if not jsonl_mode:
            output_fn(f"Run failed: {type(exc).__name__}: {exc}")
        exit_code = 1
    else:
        if not jsonl_mode:
            output_fn(response)

    if jsonl_mode and agent.listener_errors:
        first_error = agent.listener_errors[0]
        raise CLIError(
            "JSONL event output failed: "
            f"{type(first_error).__name__}: {first_error}"
        )

    if arguments.record is not None:
        if agent.last_run_record is None:
            raise CLIError("Agent produced no RunRecord to save")
        _write_run_record(arguments.record, agent.last_run_record)
        if not jsonl_mode:
            output_fn(f"Run record: {arguments.record}")
    return exit_code


def _inspect_record(
    path: Path,
    output_fn: OutputFunction,
    *,
    as_json: bool = False,
    repetition: bool = False,
) -> int:
    try:
        value = path.read_text(encoding="utf-8")
        record = RunRecord.from_json(value)
    except OSError as exc:
        raise CLIError(f"Could not read RunRecord: {path}") from exc
    except RunRecordSerializationError as exc:
        raise CLIError(f"Invalid RunRecord: {exc}") from exc

    if repetition:
        output_fn(dumps_wire(inspect_repetition(record)))
        return 0
    if as_json:
        output_fn(dumps_wire(run_record_to_wire(record)))
        return 0

    output_fn(f"Run ID: {record.run_id}")
    output_fn(f"Session ID: {record.session_id or '(none)'}")
    output_fn(f"End reason: {record.end_reason}")
    output_fn(f"Steps: {record.step_count}")
    output_fn(f"Model calls: {record.model_call_count}")
    output_fn(f"Tool calls: {record.tool_call_count}")
    output_fn(f"Tool executions: {record.tool_execution_count}")
    output_fn(f"Tool result errors: {record.tool_result_error_count}")
    output_fn(f"Approvals: {len(record.trace.approvals)}")
    for approval in record.trace.approvals:
        output_fn(
            "Approval: "
            f"step={approval.step} "
            f"tool={approval.tool_name} "
            f"call_id={approval.call_id or '(none)'} "
            f"decision={approval.decision.value}"
        )
    output_fn(
        "Trajectory compactions: "
        f"{record.trajectory_compaction_count}"
    )
    output_fn(
        "ToolResult compactions: "
        f"{record.tool_result_compaction_count}"
    )
    output_fn(
        "Estimated history tokens: "
        f"{record.sum_estimated_history_tokens}"
    )
    output_fn(
        "Estimated TaskState tokens: "
        f"{record.sum_estimated_task_state_tokens}"
    )
    output_fn(
        "Estimated tool-schema tokens: "
        f"{record.sum_estimated_tool_schema_tokens}"
    )
    return 0


def _run_benchmark(
    arguments: argparse.Namespace,
    model_factory: ModelFactory,
    output_fn: OutputFunction,
) -> int:
    tasks = _select_tasks(
        load_benchmark_tasks(arguments.tasks_root),
        arguments.task_ids,
    )
    configs = _select_configs(
        default_benchmark_configs(),
        arguments.config_ids,
    )
    model_name = arguments.model
    runner = ExperimentRunner(
        BenchmarkRunner(
            lambda task, config: model_factory(model_name)
        ),
        model_id=model_name,
    )
    results = runner.run(
        tasks,
        configs,
        repetitions=arguments.repetitions,
    )
    write_experiment_results(arguments.output, results)
    for summary in summarize_experiment(results):
        output_fn(
            f"{summary.config_id}: "
            f"{summary.success_count}/{summary.run_count} successful; "
            f"success_rate={summary.success_rate:.3f}; "
            f"avg_steps={summary.average_steps:.2f}; "
            f"avg_tool_calls={summary.average_tool_calls:.2f}; "
            f"avg_duration={summary.average_duration_seconds:.2f}s"
        )
    output_fn(
        f"Wrote {len(results)} experiment result(s) "
        f"to {arguments.output}"
    )
    return 0


def _create_agent(
    workspace: Path,
    model: Model,
    *,
    session_id: str,
    output_fn: OutputFunction,
    session: Session | None = None,
    approval_handler: ApprovalHandler | None = None,
    event_listener: Callable[[AgentEvent], None] | None = None,
    max_steps: int = 10,
    context_builder: ContextBuilder | None = None,
    context_limits: ContextLimits | None = None,
    execution_budget: ExecutionBudget | None = None,
    stagnation_advisory: bool = False,
    budget_advisory: bool = False,
    recovery_advisory: bool = False,
    fresh_verification: bool = False,
    verification_context: bool = False,
    docker_commands: bool = False,
    workspace_tracker: CommandWorkspaceTracker | None = None,
    summary_policy: SummaryPolicy | None = None,
    state_after_history: bool = False,
) -> Agent:
    registry = ToolRegistry()
    tool_options = {}
    if docker_commands:
        tool_options["execution_backend"] = DockerExecutionBackend(workspace)
    if workspace_tracker is not None:
        tool_options["workspace_tracker"] = workspace_tracker
    for tool in create_coding_tools(workspace, **tool_options):
        if docker_commands and tool.name in {"start_process", "poll_process", "stop_process"}:
            continue
        registry.register(tool)
    tool_executor = ToolExecutor(
        registry,
        approval_handler=approval_handler,
        precondition=WorkspaceDiscipline(
            workspace, require_visible_read=True,
            confirm_after_command=isinstance(context_builder, WorkingSetContextBuilder),
        ),
    )
    return Agent(
        model=model,
        tools=registry,
        tool_executor=tool_executor,
        listeners=[
            event_listener
            if event_listener is not None
            else PlainTerminalRenderer(output_fn)
        ],
        session_id=session_id,
        session=session,
        max_steps=max_steps,
        context_builder=context_builder,
        context_limits=context_limits,
        execution_budget=execution_budget,
        skills=default_coding_skills(),
        completion_policy=(
            FreshVerificationPolicy() if fresh_verification else default_coding_completion_policy()
        ),
        stagnation_advisory=stagnation_advisory,
        budget_advisory=budget_advisory,
        recovery_advisory=recovery_advisory,
        summary_policy=summary_policy,
        state_after_history=state_after_history,
        verification_context=verification_context,
    )


def _stderr_output(value: str) -> None:
    print(value, file=sys.stderr)


def _write_run_record(path: Path, record: RunRecord) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(record.to_json() + "\n", encoding="utf-8")
    except OSError as exc:
        raise CLIError(f"Could not write RunRecord: {path}") from exc


def _resolve_workspace(path: Path) -> Path:
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise CLIError(f"Workspace does not exist: {path}") from exc
    if not resolved.is_dir():
        raise CLIError(f"Workspace is not a directory: {path}")
    return resolved


def _select_tasks(
    tasks: tuple[BenchmarkTask, ...],
    requested_ids: list[str] | None,
) -> tuple[BenchmarkTask, ...]:
    if not requested_ids:
        return tasks
    requested = set(requested_ids)
    selected = tuple(
        task for task in tasks if task.task_id in requested
    )
    _require_requested(
        "task",
        requested,
        {task.task_id for task in selected},
    )
    return selected


def _select_configs(
    configs: tuple[BenchmarkConfig, ...],
    requested_ids: list[str] | None,
) -> tuple[BenchmarkConfig, ...]:
    if not requested_ids:
        return configs
    requested = set(requested_ids)
    selected = tuple(
        config
        for config in configs
        if config.config_id in requested
    )
    _require_requested(
        "config",
        requested,
        {config.config_id for config in selected},
    )
    return selected


def _require_requested(
    kind: str,
    requested: set[str],
    selected: set[str],
) -> None:
    missing = sorted(requested - selected)
    if missing:
        raise CLIError(
            f"Unknown {kind} ID(s): {', '.join(missing)}"
        )


def _default_model_factory(model_name: str) -> Model:
    load_dotenv()
    try:
        return DeepSeekModel(model=model_name)
    except ModelError as exc:
        raise CLIError(str(exc)) from exc
