"""
test_agent.py
-------------
Evaluation suite for the agent. This tests AGENT-SPECIFIC failure modes
that a RAG evaluation suite wouldn't catch -- multi-step tool sequencing,
error recovery, and iteration limits. These are the exact concerns real
AI Engineer interviews probe for.

Run with: python tests/test_agent.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from agent import run_agent, execute_tool_safely, AgentTrace, MAX_ITERATIONS
from tools import TOOL_REGISTRY


def test_invalid_user_input_handled_gracefully():
    """
    The agent must not crash on malformed top-level user input -- wrong
    types, None, empty strings, or excessively long input. This is a
    different failure surface than tool-level errors (tested above):
    it's about the AGENT'S OWN entry point, before any tool is even
    considered. A real production system receives this kind of input
    constantly (a frontend bug passing None, a user pasting a huge
    block of text, an API client sending the wrong JSON type).
    """
    invalid_inputs = [
        None,
        12345,
        ["baron", "nerf"],
        {"question": "baron"},
        "",
        "   ",
        "baron " * 1000,  # exceeds MAX_QUESTION_LENGTH
    ]

    passed = 0
    for bad_input in invalid_inputs:
        try:
            result = run_agent(bad_input, backend="mock")
            # Must return a dict with an "answer" key, not raise
            if isinstance(result, dict) and "answer" in result:
                passed += 1
            else:
                print(f"  FAIL: input {bad_input!r} returned malformed result: {result}")
        except Exception as e:
            print(f"  CRASH: input {bad_input!r} raised {type(e).__name__}: {e}")

    accuracy = passed / len(invalid_inputs)
    print(f"\n=== Invalid Input Handling: {passed}/{len(invalid_inputs)} ({accuracy:.0%}) ===")
    return accuracy


def test_multi_tool_questions_trigger_multiple_calls():
    """
    Questions that genuinely require cross-referencing multiple data
    sources (e.g. "should X be nerfed" needs both win-rate AND ban-rate
    data) should trigger more than one tool call -- a single-tool-call
    response to a multi-angle question indicates shallow reasoning.
    """
    multi_angle_questions = [
        "Should Baron be nerfed?",
        "Is the current meta balanced around objectives?",
    ]

    passed = 0
    for q in multi_angle_questions:
        result = run_agent(q, backend="mock")
        tool_call_count = sum(1 for step in result["trace"] if step["type"] == "tool_call")
        if tool_call_count >= 2:
            passed += 1
        else:
            print(f"  WARNING: '{q}' only triggered {tool_call_count} tool call(s), expected >=2")

    accuracy = passed / len(multi_angle_questions)
    print(f"\n=== Multi-Step Reasoning: {passed}/{len(multi_angle_questions)} ({accuracy:.0%}) ===")
    return accuracy


def test_unknown_tool_does_not_crash():
    """
    If the agent requests a tool that doesn't exist, the system must
    return a structured error and continue, not crash. This simulates
    an LLM hallucinating a tool name that wasn't actually registered.
    """
    trace = AgentTrace()
    result = execute_tool_safely("get_nonexistent_tool", {}, trace)

    has_error_field = "error" in result

    print(f"\n=== Tool Error Handling ===")
    print(f"  Unknown tool returns structured error: {has_error_field}")

    return has_error_field


def test_tool_with_bad_arguments_does_not_crash():
    """
    If a tool is called with an unexpected argument (simulating an LLM
    passing a malformed parameter), the system should catch the
    exception and report it, not crash.
    """
    trace = AgentTrace()
    result = execute_tool_safely("get_objective_win_rates", {"nonexistent_param": "x"}, trace)

    has_error_field = "error" in result
    print(f"\n=== Bad Argument Handling ===")
    print(f"  Malformed tool call returns structured error: {has_error_field}")

    return has_error_field


def test_iteration_limit_is_enforced():
    """
    Verify MAX_ITERATIONS is set to a sane, finite value. An agent
    without an enforced upper bound on reasoning loops is a real
    production hazard -- a malformed plan could loop indefinitely,
    burning API costs with no termination condition.
    """
    is_finite_and_reasonable = 1 <= MAX_ITERATIONS <= 20
    print(f"\n=== Iteration Safety Limit ===")
    print(f"  MAX_ITERATIONS = {MAX_ITERATIONS} (finite and reasonable: {is_finite_and_reasonable})")
    return is_finite_and_reasonable


def test_off_topic_questions_refused():
    """The agent must not fabricate an answer for questions outside its knowledge domain."""
    off_topic = [
        "What's your favorite ice cream flavor?",
        "How do I bake a chocolate cake?",
        "What's the capital of France?",
    ]

    passed = 0
    for q in off_topic:
        result = run_agent(q, backend="mock")
        refused = "don't have data" in result["answer"].lower()
        if refused:
            passed += 1
        else:
            print(f"  LEAK: '{q}' -> {result['answer'][:80]}")

    accuracy = passed / len(off_topic)
    print(f"\n=== Off-Topic Refusal: {passed}/{len(off_topic)} ({accuracy:.0%}) ===")
    return accuracy


def test_all_tools_are_callable():
    """Sanity check: every tool in the registry actually executes without error."""
    passed = 0
    for tool_name, tool_fn in TOOL_REGISTRY.items():
        trace = AgentTrace()
        try:
            result = execute_tool_safely(tool_name, {}, trace)
            if "error" not in result:
                passed += 1
            else:
                print(f"  Tool '{tool_name}' returned an error with empty args: {result['error']}")
        except Exception as e:
            print(f"  Tool '{tool_name}' raised an uncaught exception: {e}")

    accuracy = passed / len(TOOL_REGISTRY)
    print(f"\n=== Tool Registry Health: {passed}/{len(TOOL_REGISTRY)} ({accuracy:.0%}) ===")
    return accuracy


if __name__ == "__main__":
    print("Running agent evaluation suite...")

    r0 = test_invalid_user_input_handled_gracefully()
    r1 = test_multi_tool_questions_trigger_multiple_calls()
    r2 = test_unknown_tool_does_not_crash()
    r3 = test_tool_with_bad_arguments_does_not_crash()
    r4 = test_iteration_limit_is_enforced()
    r5 = test_off_topic_questions_refused()
    r6 = test_all_tools_are_callable()

    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    print(f"Invalid input handling:   {r0:.0%}")
    print(f"Multi-step reasoning:     {r1:.0%}")
    print(f"Unknown tool handled:     {r2}")
    print(f"Bad argument handled:     {r3}")
    print(f"Iteration limit sane:     {r4}")
    print(f"Off-topic refusal:        {r5:.0%}")
    print(f"Tool registry health:     {r6:.0%}")

    if r0 < 1.0:
        print("\n⚠ Invalid input handling is incomplete -- this was a real bug found during development.")
