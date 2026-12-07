import pytest

from agente_soporte.grafo import construir_grafo
from agente_soporte.marketplace import MarketplaceSimulado
from agente_soporte.modelos import ErrorConfiguracion, crear_modelo, resolver_proveedor
from tests.fakes import ModeloFalso


@pytest.fixture(autouse=True)
def sin_claves(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "MODEL"):
        monkeypatch.delenv(var, raising=False)


def test_resuelve_proveedor_por_nombre():
    assert resolver_proveedor("claude-haiku-5-5").nombre == "anthropic"
    assert resolver_proveedor("gemini-x-flash").nombre == "google"


def test_modelo_desconocido_falla_al_arrancar():
    with pytest.raises(ErrorConfiguracion, match="no corresponde"):
        resolver_proveedor("gpt-algo")


def test_falta_la_clave_del_proveedor(monkeypatch):
    monkeypatch.setenv("MODEL", "gemini-x-flash")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")  # la de otro proveedor no sirve
    with pytest.raises(ErrorConfiguracion, match="GOOGLE_API_KEY"):
        crear_modelo()


@pytest.mark.parametrize(
    "modelo, clave, clase, de_a_una",
    [
        ("claude-haiku-5-5", "ANTHROPIC_API_KEY", "ChatAnthropic", True),
        ("gemini-x-flash", "GOOGLE_API_KEY", "ChatGoogleGenerativeAI", False),
    ],
)
def test_crea_el_modelo_y_declara_capacidades(monkeypatch, modelo, clave, clase, de_a_una):
    monkeypatch.setenv(clave, "fake")
    llm, proveedor = crear_modelo(modelo)
    assert type(llm).__name__ == clase
    assert proveedor.tools_de_a_una is de_a_una


class ModeloQueAnota(ModeloFalso):
    def bind_tools(self, tools, **kwargs):
        self.__dict__["opciones"] = kwargs
        return self


@pytest.mark.parametrize("de_a_una, esperado", [(True, {"parallel_tool_calls": False}), (False, {})])
def test_el_grafo_pide_tools_de_a_una_solo_si_se_lo_indican(de_a_una, esperado):
    modelo = ModeloQueAnota(messages=iter([]))
    construir_grafo(modelo, MarketplaceSimulado(), tools_de_a_una=de_a_una)
    assert modelo.__dict__["opciones"] == esperado
