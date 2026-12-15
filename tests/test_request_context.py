"""Request assembly and budget boundaries without an Agent or model."""

from copy import deepcopy

import pytest

from pureharness.context import ContextBudgetExceeded, ContextBuilder, ContextLimits, RunContext
from pureharness.messages import Message, ToolCall, ToolResult
from pureharness.request_context import prepare_context
from pureharness.task_state import TaskStateReducer


def test_evicted_request_is_charged_once_and_recheck_is_only_a_probe():
    request = Message("user", "keep the whole request " * 20)
    history = [request, ToolCall("read", {}, "1"), ToolResult("read", "ok", "1")]
    original = deepcopy(history)
    context = RunContext(ContextBuilder())
    task = TaskStateReducer(max_current_request_chars=80).reduce(history)
    prepared = prepare_context(context, history, task)
    assert prepared.required_request == request and not prepared.needs_request
    pair_cost = context.builder.estimate_tokens(history[1:])
    # A direct bound cannot fit the pair and the newly separate request.
    with pytest.raises(ContextBudgetExceeded):
        prepared.bounded(context, history, pair_cost)
    recheck = Message("system", "check")
    schema = 17
    total = prepared.estimated_request_tokens(schema) + context.builder.estimate_tokens([recheck])
    assert prepared.recheck_fits(context, history, ContextLimits(total + 1, 1), schema, recheck)
    assert not prepared.recheck_fits(context, history, ContextLimits(total, 1), schema, recheck)
    assert history == original
    assert prepared.model_items.count(request) == 1
    assert recheck not in prepared.model_items


@pytest.mark.parametrize("after", [False, True])
def test_recovery_and_answer_reservation_preserve_the_selected_history(after):
    history = [Message("user", "old " * 200), Message("assistant", "ok"), Message("user", "task")]
    context = RunContext(ContextBuilder())
    task = TaskStateReducer().reduce(history)
    recheck = Message("system", "recheck")
    prepared = prepare_context(context, history, task, recheck=recheck, state_after_history=after)
    verification = Message("system", "latest verification")
    hint = Message("system", "hint")
    cost = context.builder.estimate_tokens([verification])
    admitted = prepared.with_optional(
        context.builder, cost, guidance=None, verification=verification, advisory=hint,
    )
    assert admitted.optional_tokens == cost
    assert hint not in admitted.model_items
    recovered = admitted.recover(context, history, admitted.compiled.estimated_tokens // 2)
    assert recovered.compiled.estimated_tokens < admitted.compiled.estimated_tokens
    assert recheck in recovered.model_items and verification in recovered.model_items
    assert (recovered.model_items.index(verification) > recovered.model_items.index(history[-1])) == after
    reserved = recovered.without_guidance()
    assert reserved.compiled is recovered.compiled
    assert reserved.optional_tokens == reserved.estimated_completion_recheck_tokens == 0
    assert recheck not in reserved.model_items and verification not in reserved.model_items
    assert prepared.model_items.count(recheck) == 1
    assert prepared.optional_tokens == 0
