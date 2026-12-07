import pytest

from agente_soporte.modelos import (
    ErrorConfiguracion,
    costo_usd,
    crear_modelo,
    resolver_proveedor,
)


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
    "modelo, clave, clase",
    [
        ("claude-haiku-5-5", "ANTHROPIC_API_KEY", "ChatAnthropic"),
        ("gemini-x-flash", "GOOGLE_API_KEY", "ChatGoogleGenerativeAI"),
    ],
)
def test_crea_el_modelo_del_proveedor(monkeypatch, modelo, clave, clase):
    monkeypatch.setenv(clave, "fake")
    llm, _ = crear_modelo(modelo)
    assert type(llm).__name__ == clase


def test_costo_por_modelo():
    tokens = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
    assert costo_usd("claude-opus-5-5", tokens) == 24.0
    assert costo_usd("gemini-3.5-flash-lite", tokens) == 2.8
    assert costo_usd("modelo-desconocido", tokens) is None
    assert costo_usd("gemini-3.5-flash-lite", {}) is None


def test_por_defecto_usa_gemini(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake")
    _, proveedor = crear_modelo()
    assert proveedor.nombre == "google"


def test_gemini_tiene_respaldos_en_orden(monkeypatch):
    from agente_soporte.modelos import crear_respaldos

    monkeypatch.setenv("GOOGLE_API_KEY", "fake")
    nombres = [m.model for m in crear_respaldos("gemini-3.5-flash-lite")]
    assert [n.removeprefix("models/") for n in nombres] == ["gemini-3.1-flash-lite", "gemini-3.8-flash"]


def test_respaldo_desactivable_y_sin_clave_se_saltea(monkeypatch):
    from agente_soporte.modelos import crear_respaldos

    monkeypatch.setenv("GOOGLE_API_KEY", "fake")
    monkeypatch.setenv("MODEL_RESPALDO", "none")
    assert crear_respaldos("gemini-3.5-flash-lite") == []
    monkeypatch.setenv("MODEL_RESPALDO", "claude-haiku-5-5,gemini-3.8-flash")  # Claude sin clave
    assert len(crear_respaldos("gemini-3.5-flash-lite")) == 1
