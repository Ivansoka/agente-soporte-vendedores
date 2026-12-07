import pytest

from support_agent.marketplace import SimulatedMarketplace


@pytest.fixture
def mp():
    """Simulated marketplace without faults and without real waits."""
    return SimulatedMarketplace(sleep=lambda s: None)
