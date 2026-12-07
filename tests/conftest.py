import pytest

from agente_soporte.marketplace import MarketplaceSimulado


@pytest.fixture
def mp():
    """Marketplace simulado sin fallas y sin esperas reales."""
    return MarketplaceSimulado(dormir=lambda s: None)
