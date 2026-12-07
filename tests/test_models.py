import pytest

from support_agent.models import (
    ConfigError,
    cost_usd,
    create_model,
    resolve_provider,
)


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "MODEL"):
        monkeypatch.delenv(var, raising=False)


def test_resolves_provider_by_name():
    assert resolve_provider("claude-haiku-5-5").name == "anthropic"
    assert resolve_provider("gemini-x-flash").name == "google"


def test_unknown_model_fails_at_startup():
    with pytest.raises(ConfigError, match="no corresponde"):
        resolve_provider("gpt-something")


def test_provider_key_is_missing(monkeypatch):
    monkeypatch.setenv("MODEL", "gemini-x-flash")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")  # another provider's key doesn't help
    with pytest.raises(ConfigError, match="GOOGLE_API_KEY"):
        create_model()


@pytest.mark.parametrize(
    "model, key, cls",
    [
        ("claude-haiku-5-5", "ANTHROPIC_API_KEY", "ChatAnthropic"),
        ("gemini-x-flash", "GOOGLE_API_KEY", "ChatGoogleGenerativeAI"),
    ],
)
def test_creates_the_provider_model(monkeypatch, model, key, cls):
    monkeypatch.setenv(key, "fake")
    llm, _ = create_model(model)
    assert type(llm).__name__ == cls


def test_cost_per_model():
    tokens = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
    assert cost_usd("claude-opus-5-5", tokens) == 24.0
    assert cost_usd("gemini-3.5-flash-lite", tokens) == 2.8
    assert cost_usd("unknown-model", tokens) is None
    assert cost_usd("gemini-3.5-flash-lite", {}) is None


def test_defaults_to_gemini(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake")
    _, provider = create_model()
    assert provider.name == "google"


def test_gemini_has_fallbacks_in_order(monkeypatch):
    from support_agent.models import create_fallbacks

    monkeypatch.setenv("GOOGLE_API_KEY", "fake")
    names = [m.model for m in create_fallbacks("gemini-3.5-flash-lite")]
    assert [n.removeprefix("models/") for n in names] == ["gemini-3.1-flash-lite", "gemini-3.8-flash"]


def test_fallbacks_can_be_disabled_and_one_without_key_is_skipped(monkeypatch):
    from support_agent.models import create_fallbacks

    monkeypatch.setenv("GOOGLE_API_KEY", "fake")
    monkeypatch.setenv("MODEL_FALLBACKS", "none")
    assert create_fallbacks("gemini-3.5-flash-lite") == []
    monkeypatch.setenv("MODEL_FALLBACKS", "claude-haiku-5-5,gemini-3.8-flash")  # Claude without key
    assert len(create_fallbacks("gemini-3.5-flash-lite")) == 1
