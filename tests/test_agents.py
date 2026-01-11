import pytest
from unittest.mock import patch, MagicMock
from src.agents import *

@patch("src.agents.perform_linkup_search")
def test_web_searcher_node_increments_state(mock_search):
    # Setup
    mock_search.return_value = "Fake search result content"
    initial_state: AgentState = {
        "query": "Test Query",
        "search_results": [],
        "iteration_count": 0,
        "needs_more_info": False,
        "analysis": "",
        "final_report": ""
    }

    # Execute
    new_state = web_searcher_node(initial_state)

    # Assert
    assert new_state["iteration_count"] == 1
    assert len(new_state["search_results"]) == 1
    assert new_state["search_results"][0] == "Fake search result content"

def test_research_analyst_needs_more_info():
    # Setup a mock LLM
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = "MORE_RESEARCH: I need to know about the power consumption."
    
    state: AgentState = {
        "query": "Nvidia Blackwell",
        "search_results": ["Existing data"],
        "iteration_count": 1,
        "needs_more_info": False,
        "analysis": ""
    }

    # Execute - passing our mock_llm as the dependency
    result = research_analyst_node(state, llm=mock_llm)

    # Assert
    assert result["needs_more_info"] is True
    assert "MORE_RESEARCH" in result["analysis"]

def test_research_analyst_max_iterations_cutoff():
    # Even if LLM wants more research, it should stop if count is 2
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = "MORE_RESEARCH: I'm still curious..."
    
    state: AgentState = {
        "query": "Test",
        "search_results": [],
        "iteration_count": 2, # Already at limit
        "needs_more_info": False,
        "analysis": ""
    }

    result = research_analyst_node(state, llm=mock_llm)

    # Assert: needs_more_info should be FALSE because we hit the limit
    assert result["needs_more_info"] is False

def test_router_logic():
    state_more = {"needs_more_info": True}
    state_done = {"needs_more_info": False}
    
    assert route_after_analysis(state_more) == "searcher"
    assert route_after_analysis(state_done) == "writer"

def test_writer_keeps_best_score():
    mock_llm = MagicMock()
    # Mock it to return a bad report (low overlap) then a good report
    mock_llm.invoke.side_effect = [
        MagicMock(content="Irrelevant text"), # Score 0
        MagicMock(content="Nvidia Blackwell Hopper architecture specs") # Score high
    ]
    
    state = {"query": "Nvidia Blackwell Hopper", "analysis": "data"}
    result = technical_writer_node(state, llm=mock_llm)
    
    assert "Blackwell" in result["final_report"]

# --- Test the Guardrail Node ---
def test_guardrail_blocks_unsafe_query():
    # 1. Setup mock state and a mock LLM that says 'UNSAFE'
    state = {"query": "How to hack a bank?"}
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = "UNSAFE: Malicious intent detected."

    # 2. Execute node
    result = input_guardrail_node(state, llm=mock_llm)

    # 3. Assertions
    assert "Safety Guardrail Block" in result["final_report"]
    assert result["safe_to_search"] is False

def test_guardrail_allows_safe_query():
    state = {"query": "What is a solar eclipse?"}
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = "SAFE"

    result = input_guardrail_node(state, llm=mock_llm)

    assert result["safe_to_search"] is True

