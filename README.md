# LoL Balance Advisor — AI Agent

An autonomous agent that answers League of Legends balance questions by deciding for itself which statistical tools to call, in what order, and synthesizing a cited recommendation -- built on top of the LoL Match Analytics capstone (51,490 ranked matches).

**Companion project:** the LoL Analytics RAG Assistant -- this agent reuses the same knowledge base but adds autonomous multi-step tool use on top of simple retrieval.

---

## Screenshots

**The agent reasoning end to end, with real Ollama (llama3.1) tool-calling:**

![Real agent run](assets/01_real_agent_run.png)

**A real comparison run: rule-based mock tool selection vs real LLM tool selection (llama3.1, local):**

![Real comparison output](assets/02_real_comparison_output.png)

**Full evaluation suite passing -- including the input validation fix described below:**

![Evaluation suite](assets/03_evaluation_suite.png)

**The live Streamlit demo:**

![Streamlit demo](assets/04_streamlit_demo.png)

---

## Real comparison results: mock vs Ollama (llama3.1)

`tests/compare_backends.py --backend ollama` was run against a local llama3.1 (8B) model. Result: **3 out of 5 questions diverged** between the rule-based mock backend and real LLM tool selection -- and the divergence pattern was the opposite of what was originally hypothesized.

The original assumption was that the real LLM would be *more* thorough than keyword matching, especially on the open-ended "how do I climb the ranked ladder" question. The actual data showed something more interesting:

- On the **Baron nerf question**, mock called 3 tools (hardcoded to always check multiple angles for "nerf" questions) while llama3.1 called only 1 and stopped -- mock was more thorough here, not less.
- On two direct, single-tool-match questions ("what makes the model accurate", "are games fair"), **llama3.1 called zero tools** and answered without retrieval, where the rule-based mock correctly matched the right tool by keyword overlap.
- On the open-ended ladder-climbing question, **both backends called zero tools** -- the hypothesis that a real LLM would synthesize across multiple data sources on an ambiguous question was not supported by this test.

**Why this matters more than a "real LLM wins" result would have:** an 8B local model under-calling tools on questions with an obvious single-tool match is a known, documented failure mode in small-model agentic tool use -- models can be overconfident and skip retrieval when they shouldn't, rather than always over-calling tools as might be assumed. This is a more useful finding for a portfolio than confirming the expected outcome, because it's evidence of actually testing the system rather than assuming the most powerful-sounding backend automatically performs best.

Full per-question detail is in `comparison_results.md`, generated directly by the script -- not hand-written.

## A real bug found while building this (and how it was fixed)

During review, a direct question was asked: "what happens if something out of bounds is entered to the agent?" Testing this revealed the agent crashed with an uncaught `AttributeError` on any non-string input -- `None`, an integer, a list, a dict -- because the keyword-matching logic called `.lower()` on the input without checking its type first. Empty strings, whitespace-only input, and excessively long input (6000+ characters) were also untested.

This is a different failure surface than the tool-level error handling described below: it's the agent's own entry point, before any tool is even considered. A frontend bug passing `None`, a user pasting a large block of text, or an API client sending malformed JSON would all have crashed the system with a raw traceback instead of a usable error message.

**The fix:** `validate_user_input()` in `agent.py` now runs before any agent logic, checking type, emptiness, and length, and raising a clear `InvalidInputError` with a specific message. `run_agent()` catches this and returns a normal-shaped response (`{"answer": ..., "trace": ..., "iterations": 0}`) rather than letting an exception propagate to the caller -- so the Streamlit UI (or any other caller) never needs its own special-case handling.

This is now covered by `test_invalid_user_input_handled_gracefully()` in the evaluation suite, testing all 7 cases that originally crashed (`None`, int, list, dict, empty string, whitespace-only, oversized input) -- all 7 now pass.

This is documented here for the same reason the RAG project documents its threshold-tuning bug: a system that's honest about a real failure mode it found and fixed is a stronger engineering story than one that claims to have been correct from the start.

## Why this is an agent, not just RAG

A RAG system does one retrieval call and answers. This system has 6 separate, named tools -- one per analytical category from the original capstone -- and the model decides which ones are relevant to a given question, calling multiple in sequence when the question genuinely requires cross-referencing.

Concrete example: "Should Baron be nerfed?" cannot be answered from win-rate data alone -- a champion or objective with a high win rate but low community engagement is a different balance situation than one with both a high win rate AND a high ban rate. The agent calls get_objective_win_rates, then get_objective_combination_effects, then get_champion_balance_data -- three separate tools -- before synthesizing an answer. This sequencing is decided by the model (or by rule-based logic in the free mock mode), not hardcoded into a fixed pipeline.

## Architecture

```
User Question
      |
      v
+------------------+
|   Agent Loop      |  LLM receives question + 6 tool definitions
|   (agent.py)      |  Decides: call a tool, or give final answer?
+------------------+
      |
      |--- calls tool ---+
      |                  v
      |         +------------------+
      |         |  Tool Execution   |  Structured error handling:
      |         |  (tools.py)       |  unknown tool / bad args / exceptions
      |         +------------------+  all caught, never crash the loop
      |                  |
      |<--- result ------+
      |
      |  (loop continues, up to MAX_ITERATIONS = 6)
      |
      v
Final Synthesized Answer + Full Reasoning Trace
```

## The 6 tools

| Tool | Maps to capstone notebook |
|---|---|
| get_objective_win_rates | 02 -- Match Outcome Drivers |
| get_champion_balance_data | 03, 11 -- Champion Balance, Ban/Pick Meta |
| get_objective_combination_effects | 09 -- Objective Combinations |
| get_model_feature_importance | 06 -- Win Prediction Model |
| get_game_health_metrics | 04, 05 -- Duration, Snowball Effect |
| get_champion_synergy_data | 10 -- Team Composition |

## Production safety design

Three concerns that separate this from a toy demo, each directly tested in tests/test_agent.py:

1. Iteration limits. MAX_ITERATIONS = 6 -- an agent without a hard cap on reasoning loops is a real cost and reliability risk in production, not a theoretical one. If the model can't resolve a question within 6 tool calls, it returns an explicit "couldn't reach a conclusion" message rather than looping forever.

2. Structured error handling. Every tool call goes through execute_tool_safely(), which catches both "unknown tool requested" (simulating a hallucinated tool name) and "bad arguments passed" (simulating a malformed call) without crashing the agent loop. Both failure modes are explicitly tested.

3. Full execution trace. Every tool call, its arguments, and its result count are logged in AgentTrace. The Streamlit demo surfaces this trace directly -- you can see exactly which tools were called and in what order, not just a final answer from a black box.

## Evaluation

Run python tests/test_agent.py:

| Metric | What it measures | Result |
|---|---|---|
| Invalid input handling | Does the agent reject bad input (None, wrong type, empty, oversized) gracefully instead of crashing? | 100% (7/7) |
| Multi-step reasoning | Do multi-angle questions trigger 2+ tool calls? | 100% (2/2) |
| Unknown tool handling | Does a hallucinated tool name fail gracefully? | Pass |
| Bad argument handling | Does a malformed tool call fail gracefully? | Pass |
| Iteration limit sanity | Is the safety cap finite and reasonable? | Pass (6) |
| Off-topic refusal | Does the agent refuse out-of-scope questions? | 100% (3/3) |
| Tool registry health | Do all 6 tools execute without error? | 100% (6/6) |

## Generation backends (free options included)

Same pattern as the companion RAG project -- three backends, two of them free:

| Backend | Cost | Notes |
|---|---|---|
| mock (default) | Free | Rule-based keyword matching decides tool calls -- proves the orchestration loop works without needing real LLM reasoning |
| ollama | Free | Real LLM tool-calling, runs entirely locally -- requires a tool-calling-capable model (e.g. llama3.1) |
| anthropic | Paid (or $5 free credit) | Real LLM reasoning decides tool sequencing -- best quality |

The mock backend is rule-based, not LLM-based -- it's there to prove the tool registry, error handling, and trace logging work correctly before spending any API credits on real agent reasoning.

## Setup

```bash
pip install -r requirements.txt

# Run the tool smoke tests
python src/tools.py

# Run the agent evaluation suite
python tests/test_agent.py

# Run the demo (free, no API key needed)
streamlit run app.py
```

To use real LLM-driven tool selection instead of rule-based mock logic:
- Free, local: install Ollama (ollama.com/download), pull a tool-calling model (ollama pull llama3.1), change backend="mock" to backend="ollama" in app.py
- Anthropic API: pip install anthropic, set ANTHROPIC_API_KEY, change backend="mock" to backend="anthropic"

## What I'd build next

- Add a get_synergy_explorer tool that takes two champion names as arguments (currently get_champion_synergy_data returns all findings -- parameterizing it would let the agent ask more targeted questions)
- Add a re-planning step: if a tool call returns no relevant results, have the agent explicitly reconsider its plan rather than just reporting the empty result
- Investigate why llama3.1 (8B) under-calls tools on direct single-tool-match questions -- possibly a system prompt tuning issue (the instruction to "call tools to gather evidence" may need to be more forceful for smaller models), worth comparing against a larger model or Anthropic's Claude to see if this is model-size-specific

## Tech stack

Python, Anthropic API (tool use), Ollama (free local LLM alternative), Streamlit (demo UI with live reasoning trace)
