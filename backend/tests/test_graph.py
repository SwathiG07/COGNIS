import pytest
from app.agents.graph import create_cognis_graph
from app.agents.state import create_initial_state

@pytest.mark.asyncio
async def test_graph_initialization():
    graph = create_cognis_graph()
    assert graph is not None

@pytest.mark.asyncio
async def test_graph_state_typing():
    state = create_initial_state("proj_1", "ds_1", "path.csv", "churn")
    assert state["project_id"] == "proj_1"
    assert state["pipeline_status"] == "running"
    assert state["events"] == []
    assert state["errors"] == []
