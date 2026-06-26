"""
tools.py
--------
Defines the discrete "tools" the agent can call. This is the core
architectural decision in any agent system: instead of one big retrieval
call (like the RAG project), the agent has SEPARATE, NAMED tools for
each category of analysis, and decides for itself which ones to call,
in what order, based on the question.

WHY THIS MATTERS FOR THE PORTFOLIO STORY:
A RAG system answers "what does the data say about X". An agent decides
"to answer this, I need to check X, then Y, then synthesize." That
decision-making loop -- not just having tools, but autonomously
sequencing them -- is the actual skill gap between a RAG demo and an
agent demo. Each tool below maps to one of the 12 capstone notebooks'
analytical categories, so the agent is genuinely reasoning across your
real statistical work, not just calling mock functions.
"""

import json
from pathlib import Path
from typing import Dict, List

DATA_DIR = Path(__file__).parent.parent / "data"


def _load_docs_by_topic(topic: str) -> List[Dict]:
    """Helper: load all knowledge base documents matching a topic tag."""
    docs = []
    for filepath in sorted(DATA_DIR.glob("*.json")):
        if filepath.name == "_manifest.json":
            continue
        with open(filepath) as f:
            doc = json.load(f)
        if doc.get("topic") == topic:
            docs.append(doc)
    return docs


# ── Tool 1: Objective win rate lookup ──────────────────────────────────────────

def get_objective_win_rates(objective_name: str = "") -> Dict:
    """
    Tool: Look up win rate statistics for early-game objectives
    (First Blood, First Tower, First Dragon, First Baron, First Inhibitor).

    Args:
        objective_name: optional filter, e.g. "baron". Empty string returns all.

    Returns: dict with matching findings and their source notebooks.
    """
    docs = _load_docs_by_topic("objective_win_rates")
    if objective_name:
        docs = [d for d in docs if objective_name.lower() in d["content"].lower()]

    return {
        "tool": "get_objective_win_rates",
        "results": [{"finding": d["content"], "source": d["source_notebook"]} for d in docs],
    }


# ── Tool 2: Champion balance lookup ────────────────────────────────────────────

def get_champion_balance_data(champion_name: str = "") -> Dict:
    """
    Tool: Look up statistical balance findings -- which champions are
    flagged as over/underpowered, ban rate vs win rate analysis, and
    "stealth OP" detection (high win rate, low ban rate).

    Args:
        champion_name: optional filter, e.g. "Yasuo". Empty string returns all.

    Returns: dict with matching findings and their source notebooks.
    """
    docs = (
        _load_docs_by_topic("champion_balance")
        + _load_docs_by_topic("ban_rate_meta")
        + _load_docs_by_topic("stealth_op_champions")
    )
    if champion_name:
        docs = [d for d in docs if champion_name.lower() in d["content"].lower()]

    return {
        "tool": "get_champion_balance_data",
        "results": [{"finding": d["content"], "source": d["source_notebook"]} for d in docs],
    }


# ── Tool 3: Objective combination / synergy lookup ─────────────────────────────

def get_objective_combination_effects() -> Dict:
    """
    Tool: Look up findings about COMBINED objective effects -- e.g. does
    securing Baron AND Dragon together have a synergistic (more than
    additive) effect on win probability? This is distinct from single
    objective win rates -- it's specifically about interaction effects.

    Returns: dict with matching findings and their source notebooks.
    """
    docs = _load_docs_by_topic("objective_combinations") + _load_docs_by_topic("interaction_effects")
    return {
        "tool": "get_objective_combination_effects",
        "results": [{"finding": d["content"], "source": d["source_notebook"]} for d in docs],
    }


# ── Tool 4: Model feature importance lookup ─────────────────────────────────────

def get_model_feature_importance() -> Dict:
    """
    Tool: Look up the win-prediction model's findings -- overall accuracy
    (AUC), and which features the model found most/least important via
    permutation importance. Useful for questions about WHICH factors
    matter most for winning, backed by the predictive model rather than
    simple win-rate statistics alone.

    Returns: dict with matching findings and their source notebooks.
    """
    docs = _load_docs_by_topic("win_prediction_model") + _load_docs_by_topic("feature_importance")
    return {
        "tool": "get_model_feature_importance",
        "results": [{"finding": d["content"], "source": d["source_notebook"]} for d in docs],
    }


# ── Tool 5: Game health / comeback rate lookup ──────────────────────────────────

def get_game_health_metrics() -> Dict:
    """
    Tool: Look up game health findings -- average match duration,
    distribution normality, and comeback rate (how often teams behind
    in objectives still win). Useful for questions about whether the
    game feels "fair" or too deterministic.

    Returns: dict with matching findings and their source notebooks.
    """
    docs = _load_docs_by_topic("game_duration") + _load_docs_by_topic("comeback_rate")
    return {
        "tool": "get_game_health_metrics",
        "results": [{"finding": d["content"], "source": d["source_notebook"]} for d in docs],
    }


# ── Tool 6: Champion synergy lookup ─────────────────────────────────────────────

def get_champion_synergy_data() -> Dict:
    """
    Tool: Look up findings about champion pair synergy -- which champion
    combinations win more often together than their individual win rates
    would predict.

    Returns: dict with matching findings and their source notebooks.
    """
    docs = _load_docs_by_topic("champion_synergy")
    return {
        "tool": "get_champion_synergy_data",
        "results": [{"finding": d["content"], "source": d["source_notebook"]} for d in docs],
    }


# ── Tool registry: maps tool names to functions + JSON schemas for the LLM ─────

TOOL_REGISTRY = {
    "get_objective_win_rates": get_objective_win_rates,
    "get_champion_balance_data": get_champion_balance_data,
    "get_objective_combination_effects": get_objective_combination_effects,
    "get_model_feature_importance": get_model_feature_importance,
    "get_game_health_metrics": get_game_health_metrics,
    "get_champion_synergy_data": get_champion_synergy_data,
}

# Anthropic-format tool schemas -- this is what gets passed to the API
# so the model knows what tools exist and what arguments they take.
ANTHROPIC_TOOL_SCHEMAS = [
    {
        "name": "get_objective_win_rates",
        "description": "Look up win rate statistics for early-game objectives (First Blood, First Tower, First Dragon, First Baron, First Inhibitor).",
        "input_schema": {
            "type": "object",
            "properties": {
                "objective_name": {
                    "type": "string",
                    "description": "Optional filter, e.g. 'baron' or 'dragon'. Leave empty to get all objectives.",
                }
            },
        },
    },
    {
        "name": "get_champion_balance_data",
        "description": "Look up champion balance findings: which champions are statistically over/underpowered, ban rate vs win rate analysis, and 'stealth OP' detection.",
        "input_schema": {
            "type": "object",
            "properties": {
                "champion_name": {
                    "type": "string",
                    "description": "Optional filter, e.g. 'Yasuo'. Leave empty to get all balance findings.",
                }
            },
        },
    },
    {
        "name": "get_objective_combination_effects",
        "description": "Look up findings about COMBINED objective effects and interaction terms -- whether securing multiple objectives together has a synergistic effect beyond each individually.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_model_feature_importance",
        "description": "Look up the win-prediction model's accuracy (AUC) and which features the model found most/least important.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_game_health_metrics",
        "description": "Look up game health findings: average match duration and comeback rate (how often teams behind in objectives still win).",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_champion_synergy_data",
        "description": "Look up champion pair synergy findings -- which combinations win more often together than expected.",
        "input_schema": {"type": "object", "properties": {}},
    },
]


if __name__ == "__main__":
    # Quick smoke test of each tool
    print(get_objective_win_rates("baron"))
    print()
    print(get_champion_balance_data("yasuo"))
    print()
    print(get_objective_combination_effects())
