import pytest
from app.agents.manager import ManagerService

@pytest.mark.asyncio
async def test_manager_initialization():
    # As long as it initializes without error, the structure is correct.
    manager = ManagerService()
    assert manager is not None
    assert manager.llm.model == "gemini-2.5-flash"
