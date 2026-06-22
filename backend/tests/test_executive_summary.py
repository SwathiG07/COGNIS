import pytest
from app.agents.manager import ManagerService

@pytest.mark.asyncio
async def test_generate_executive_summary_signature():
    manager = ManagerService()
    # Check that method exists and can be mocked/called
    assert hasattr(manager, 'generate_executive_summary')
