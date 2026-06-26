"""
app.py
------
Streamlit demo for the LoL Balance Advisor Agent.
Run with: streamlit run app.py

Unlike a typical chatbot demo, this UI deliberately surfaces the agent's
reasoning trace -- which tools it called, in what order, and why -- since
that visible multi-step behavior is the entire point of an agent over a
simple RAG lookup.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import streamlit as st
from agent import run_agent
from tools import TOOL_REGISTRY

st.set_page_config(page_title="LoL Balance Advisor", page_icon=":bar_chart:", layout="centered")

# ── Custom styling: tighter type scale, no default Streamlit chrome feel ──────
st.markdown("""
<style>
    .block-container { padding-top: 2.5rem; padding-bottom: 3rem; max-width: 760px; }

    h1 { font-size: 1.65rem !important; font-weight: 650 !important; letter-spacing: -0.01em; margin-bottom: 0.3rem !important; }

    .subtitle { color: rgba(120,120,120,0.95); font-size: 0.97rem; line-height: 1.55; margin-bottom: 1.6rem; }

    .section-label {
        font-size: 0.78rem; font-weight: 600; text-transform: uppercase;
        letter-spacing: 0.06em; color: rgba(130,130,130,0.85);
        margin-top: 1.7rem; margin-bottom: 0.6rem;
    }

    div[data-testid="stButton"] button {
        border-radius: 8px; border: 1px solid rgba(130,130,130,0.25);
        font-size: 0.88rem; font-weight: 450; padding: 0.5rem 0.8rem;
        background: transparent; transition: border-color 0.15s ease;
    }
    div[data-testid="stButton"] button:hover {
        border-color: rgba(120,120,180,0.6); color: inherit;
    }

    div[data-testid="stTextInput"] input {
        border-radius: 8px; font-size: 0.93rem;
    }

    .trace-step {
        font-size: 0.84rem; font-family: ui-monospace, 'SF Mono', Menlo, monospace;
        color: rgba(110,110,110,0.95); padding: 0.25rem 0; line-height: 1.5;
    }
    .trace-step .tool-name { color: rgba(90,110,200,0.95); font-weight: 600; }

    .answer-card {
        border-left: 2.5px solid rgba(110,130,210,0.55);
        background: rgba(120,130,200,0.05);
        padding: 0.9rem 1.1rem; border-radius: 6px;
        font-size: 0.96rem; line-height: 1.6; margin-top: 0.4rem;
    }

    .meta-line {
        font-size: 0.78rem; color: rgba(140,140,140,0.85);
        margin-top: 0.5rem;
    }

    .footer-note {
        font-size: 0.78rem; color: rgba(140,140,140,0.75);
        line-height: 1.6; margin-top: 2.2rem;
        border-top: 1px solid rgba(130,130,130,0.15); padding-top: 1rem;
    }

    div[data-testid="stExpander"] {
        border: 1px solid rgba(130,130,130,0.18); border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("# LoL Balance Advisor")
st.markdown(
    '<div class="subtitle">An agent that decides for itself which statistical tools to call, '
    'and in what order, when answering balance questions about the '
    '<a href="https://github.com/harshp9945/lol-match-analytics">LoL Match Analytics capstone</a> '
    '&mdash; 51,490 ranked matches.</div>',
    unsafe_allow_html=True,
)

with st.expander("How this differs from a simple RAG chatbot"):
    tool_list = "\n".join(f"- `{name}`" for name in TOOL_REGISTRY.keys())
    st.markdown(f"""
A RAG system does one retrieval call and answers. This agent has **{len(TOOL_REGISTRY)} separate tools** — one per analytical category — and decides for itself which ones are relevant, calling several in sequence when a question needs cross-referencing.

For example, *"Should Baron be nerfed?"* needs both win-rate data **and** objective-combination data before a recommendation makes sense. A single statistic in isolation can be misleading.

**Available tools:**

{tool_list}

The agent has a hard limit of 6 reasoning steps, and every tool call has structured error handling so a failed call doesn't crash the chain.
""")

# ── Sample questions ─────────────────────────────────────────────────────────────
st.markdown('<div class="section-label">Try a question</div>', unsafe_allow_html=True)

sample_questions = [
    "Should Baron be nerfed?",
    "Is Yasuo overpowered?",
    "How accurate is the win prediction model?",
    "Is the game too deterministic?",
]

selected_query = None
cols = st.columns(2)
for i, q in enumerate(sample_questions):
    if cols[i % 2].button(q, use_container_width=True, key=f"sample_{i}"):
        selected_query = q

query = st.text_input(
    "Or ask your own",
    value=selected_query or "",
    placeholder="e.g. Should I ban Baron in games?",
    label_visibility="collapsed",
)

# ── Result ─────────────────────────────────────────────────────────────────────
if query:
    with st.spinner("Thinking..."):
        result = run_agent(query, backend="ollama")

    tool_steps = [s for s in result["trace"] if s["type"] == "tool_call"]
    error_steps = [s for s in result["trace"] if s["type"] == "tool_error"]

    st.markdown('<div class="section-label">Reasoning trace</div>', unsafe_allow_html=True)

    if not tool_steps and not error_steps:
        st.markdown(
            '<div class="trace-step">No tools called — question was answered directly or refused.</div>',
            unsafe_allow_html=True,
        )
    else:
        for i, step in enumerate(tool_steps, 1):
            st.markdown(
                f'<div class="trace-step">'
                f'<span class="tool-name">{step["tool"]}</span>'
                f'({", ".join(f"{k}={v!r}" for k, v in step["input"].items())}) '
                f'&rarr; {step["result_summary"]}'
                f'</div>',
                unsafe_allow_html=True,
            )
        for step in error_steps:
            st.markdown(
                f'<div class="trace-step" style="color:rgba(200,90,90,0.9)">'
                f'error in {step["tool"]} &mdash; {step["error"]}</div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-label">Answer</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="answer-card">{result["answer"]}</div>', unsafe_allow_html=True)

    st.markdown(
        f'<div class="meta-line">Resolved in {len(tool_steps)} tool call'
        f'{"s" if len(tool_steps) != 1 else ""}, {result["iterations"]} reasoning iteration'
        f'{"s" if result["iterations"] != 1 else ""}.</div>',
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="footer-note">This demo runs a free rule-based mock agent (keyword matching decides tool '
    'calls) so it works without an API key. Swap to <code>backend="anthropic"</code> or '
    '<code>backend="ollama"</code> in <code>agent.py</code> for real LLM-driven tool selection &mdash; see README.</div>',
    unsafe_allow_html=True,
)
