"""
agent.py
--------
The agent orchestration loop. This is the piece that distinguishes an
"agent" from a RAG system: instead of one retrieval -> one answer, the
LLM decides WHICH tools to call, in WHAT order, potentially calling
several in sequence, before producing a final synthesized answer.

THE CORE LOOP (this is the actual skill being demonstrated):
1. Send the user's question + available tools to the LLM.
2. The LLM either calls a tool, or gives a final answer.
3. If it calls a tool, we run it, feed the result back, and loop again.
4. This continues until the LLM has enough information to answer, or
   we hit a safety limit on iterations (preventing infinite loops).

This file also implements the two production concerns that separate a
toy demo from something worth showing in an interview:
- Iteration limits (an agent that loops forever on a bad plan is a
  real production risk, not just a theoretical one)
- Tool-call error handling (what happens if a tool call fails or
  returns nothing useful -- does the agent recover or crash?)
- A full execution trace, so every tool call and reasoning step is
  visible and debuggable, not a black box.
"""

import json
import os
from typing import Dict, List

from tools import TOOL_REGISTRY, ANTHROPIC_TOOL_SCHEMAS

MAX_ITERATIONS = 6
MAX_QUESTION_LENGTH = 2000  # guards against extremely long input wasting tokens/cost


class InvalidInputError(Exception):
    """Raised when user input fails validation before reaching the agent loop."""
    pass


def validate_user_input(user_question) -> str:
    """
    Validate and normalize user input BEFORE it reaches any agent logic.

    This is the actual entry-point guard that was missing: without it,
    a non-string input (None, int, list, dict) crashes with a raw
    AttributeError deep inside keyword matching, which is exactly the
    kind of ungraceful failure a production system can't ship with.

    Returns the cleaned question string, or raises InvalidInputError
    with a clear message if the input can't be used at all.
    """
    if user_question is None:
        raise InvalidInputError("No question was provided (received None).")

    if not isinstance(user_question, str):
        raise InvalidInputError(
            f"Question must be text, received {type(user_question).__name__} instead."
        )

    cleaned = user_question.strip()

    if not cleaned:
        raise InvalidInputError("Question was empty or contained only whitespace.")

    if len(cleaned) > MAX_QUESTION_LENGTH:
        raise InvalidInputError(
            f"Question is too long ({len(cleaned)} characters, max {MAX_QUESTION_LENGTH}). "
            f"Please ask a more specific, shorter question."
        )

    return cleaned

SYSTEM_PROMPT = """You are a League of Legends balance analysis agent. You have access to tools \
that query real statistical findings from a 51,490-match analytics project.

Your job: answer balance and strategy questions by calling the relevant tools, gathering \
evidence from MULTIPLE angles when the question warrants it, then synthesizing a clear, \
cited recommendation.

Rules:
1. Call tools to gather evidence before answering -- do not answer from general knowledge.
2. For questions about whether something should be "nerfed" or "buffed", check at least \
   TWO different tools (e.g. win rate data AND ban rate data) before concluding, since a \
   single statistic can be misleading on its own.
3. If a tool returns no relevant results, say so explicitly rather than guessing.
4. Always cite the source notebook for every claim in your final answer.
5. Keep your final answer to 3-5 sentences, structured as: finding, evidence, recommendation.
"""


class AgentTrace:
    """Captures every step of the agent's reasoning for debugging and transparency."""

    def __init__(self):
        self.steps: List[Dict] = []

    def log_tool_call(self, tool_name: str, tool_input: dict, tool_result: dict):
        self.steps.append({
            "type": "tool_call",
            "tool": tool_name,
            "input": tool_input,
            "result_summary": f"{len(tool_result.get('results', []))} finding(s) returned",
        })

    def log_tool_error(self, tool_name: str, error: str):
        self.steps.append({
            "type": "tool_error",
            "tool": tool_name,
            "error": error,
        })

    def log_final_answer(self, answer: str):
        self.steps.append({"type": "final_answer", "answer": answer})

    def print_trace(self):
        print("\n--- AGENT EXECUTION TRACE ---")
        for i, step in enumerate(self.steps, 1):
            if step["type"] == "tool_call":
                print(f"  Step {i}: called `{step['tool']}({step['input']})` -> {step['result_summary']}")
            elif step["type"] == "tool_error":
                print(f"  Step {i}: ERROR calling `{step['tool']}`: {step['error']}")
            elif step["type"] == "final_answer":
                print(f"  Step {i}: FINAL ANSWER produced")
        print("--- END TRACE ---\n")


def execute_tool_safely(tool_name: str, tool_input: dict, trace: AgentTrace) -> dict:
    """
    Run a tool call with error handling. If the tool doesn't exist or
    raises an exception, return a structured error instead of crashing
    the whole agent loop -- this is the difference between a script and
    a production-minded agent.
    """
    if tool_name not in TOOL_REGISTRY:
        error_msg = f"Unknown tool requested: {tool_name}"
        trace.log_tool_error(tool_name, error_msg)
        return {"error": error_msg}

    try:
        result = TOOL_REGISTRY[tool_name](**tool_input)
        trace.log_tool_call(tool_name, tool_input, result)
        return result
    except Exception as e:
        error_msg = str(e)
        trace.log_tool_error(tool_name, error_msg)
        return {"error": f"Tool execution failed: {error_msg}"}


def run_agent_ollama(user_question: str, model: str = "llama3.1") -> Dict:
    """
    Run the agent loop using Ollama -- a real LLM with tool-calling,
    running entirely locally and for free. Requires Ollama installed
    and a tool-calling-capable model pulled (e.g. llama3.1, mistral).

    Note: tool-calling support varies by Ollama model -- check the
    model's documentation. This is included as the free alternative
    to the Anthropic backend, following the same pattern as the
    RAG project's generator.py.
    """
    import ollama

    trace = AgentTrace()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_question},
    ]

    # Convert Anthropic-format schemas to Ollama's expected tool format
    ollama_tools = [
        {
            "type": "function",
            "function": {
                "name": schema["name"],
                "description": schema["description"],
                "parameters": schema["input_schema"],
            },
        }
        for schema in ANTHROPIC_TOOL_SCHEMAS
    ]

    for iteration in range(MAX_ITERATIONS):
        response = ollama.chat(model=model, messages=messages, tools=ollama_tools)
        message = response["message"]

        tool_calls = message.get("tool_calls", [])
        if not tool_calls:
            final_text = message.get("content", "")
            trace.log_final_answer(final_text)
            return {"answer": final_text, "trace": trace.steps, "iterations": iteration + 1}

        messages.append(message)
        for call in tool_calls:
            tool_name = call["function"]["name"]
            tool_args = call["function"]["arguments"]
            result = execute_tool_safely(tool_name, tool_args, trace)
            messages.append({"role": "tool", "content": json.dumps(result)})

    trace.log_final_answer("[Agent reached max iterations without a final answer]")
    return {
        "answer": "Reasoning limit reached without a conclusion.",
        "trace": trace.steps,
        "iterations": MAX_ITERATIONS,
    }


def run_agent_anthropic(user_question: str, api_key: str = None) -> Dict:
    """
    Run the full agent loop using the real Anthropic API with tool use.
    Requires: pip install anthropic, ANTHROPIC_API_KEY environment variable.
    """
    import anthropic

    client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
    trace = AgentTrace()

    messages = [{"role": "user", "content": user_question}]

    for iteration in range(MAX_ITERATIONS):
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            tools=ANTHROPIC_TOOL_SCHEMAS,
            messages=messages,
        )

        tool_calls = [block for block in response.content if block.type == "tool_use"]

        if not tool_calls:
            final_text = "".join(block.text for block in response.content if block.type == "text")
            trace.log_final_answer(final_text)
            return {"answer": final_text, "trace": trace.steps, "iterations": iteration + 1}

        messages.append({"role": "assistant", "content": response.content})

        tool_results = []
        for call in tool_calls:
            result = execute_tool_safely(call.name, call.input, trace)
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": call.id,
                "content": json.dumps(result),
            })

        messages.append({"role": "user", "content": tool_results})

    trace.log_final_answer("[Agent reached max iterations without a final answer]")
    return {
        "answer": "I wasn't able to reach a conclusion within the allowed reasoning steps. Try a more specific question.",
        "trace": trace.steps,
        "iterations": MAX_ITERATIONS,
    }


def run_agent_mock(user_question: str) -> Dict:
    """
    A free, offline mock agent for testing the tool-calling and trace
    logic without an API key. Uses simple keyword matching to decide
    which tools to call, rather than real LLM reasoning -- this proves
    the orchestration loop, tool registry, and error handling work
    correctly before spending any API credits.
    """
    trace = AgentTrace()
    question_lower = user_question.lower()
    findings = []

    if any(word in question_lower for word in ["baron", "dragon", "tower", "inhibitor", "objective"]):
        result = execute_tool_safely("get_objective_win_rates", {"objective_name": ""}, trace)
        findings.extend(result.get("results", []))

        result2 = execute_tool_safely("get_objective_combination_effects", {}, trace)
        findings.extend(result2.get("results", []))

    if any(word in question_lower for word in ["nerf", "buff", "overpowered", "balance", "ban"]):
        result = execute_tool_safely("get_champion_balance_data", {"champion_name": ""}, trace)
        findings.extend(result.get("results", []))

    if any(word in question_lower for word in ["model", "predict", "accuracy", "important"]):
        result = execute_tool_safely("get_model_feature_importance", {}, trace)
        findings.extend(result.get("results", []))

    if any(word in question_lower for word in ["comeback", "duration", "fair", "deterministic"]):
        result = execute_tool_safely("get_game_health_metrics", {}, trace)
        findings.extend(result.get("results", []))

    if not findings:
        answer = "I don't have data relevant to that question in this knowledge base."
    else:
        answer = "[MOCK ANSWER -- replace with real LLM synthesis]\n\n" + "\n\n".join(
            f"- {f['finding']} (Source: {f['source']})" for f in findings[:4]
        )

    trace.log_final_answer(answer)
    return {"answer": answer, "trace": trace.steps, "iterations": 1}


def run_agent(user_question, backend: str = "mock") -> Dict:
    """
    Entry point. backend: 'mock' (free) | 'ollama' (free, local) | 'anthropic' (best quality).

    This function validates input BEFORE dispatching to any backend.
    Invalid input (None, wrong type, empty, too long) returns a
    structured error response with the same shape as a normal answer,
    rather than raising an exception -- callers (like the Streamlit UI)
    can rely on always getting back a dict with an "answer" key.
    """
    try:
        clean_question = validate_user_input(user_question)
    except InvalidInputError as e:
        return {
            "answer": f"I can't process that question: {e}",
            "trace": [{"type": "input_validation_error", "error": str(e)}],
            "iterations": 0,
        }

    if backend == "mock":
        return run_agent_mock(clean_question)
    elif backend == "ollama":
        return run_agent_ollama(clean_question)
    elif backend == "anthropic":
        return run_agent_anthropic(clean_question)
    else:
        raise ValueError(f"Unknown backend: {backend}")


if __name__ == "__main__":
    test_questions = [
        "Should Baron be nerfed?",
        "Is Yasuo overpowered and should they be banned more?",
        "How accurate is the win prediction model and what matters most?",
        "What's your favorite ice cream flavor?",
    ]

    for q in test_questions:
        print(f"\n{'='*60}")
        print(f"QUESTION: {q}")
        result = run_agent(q, backend="mock")
        print(f"\nANSWER:\n{result['answer']}")
        trace = AgentTrace()
        trace.steps = result["trace"]
        trace.print_trace()
