"""TrustedRouter provider wiring: registry, wire model names, Jarvis catalog."""
import sys
import types
from unittest.mock import Mock

import pytest

from omicverse.jarvis import model_registry
from omicverse.jarvis.setup_wizard import _PROVIDER_MODEL_CHOICES, _PROVIDER_ORDER
from omicverse.utils.agent_backend import OmicVerseLLMBackend
from omicverse.utils.model_config import ModelConfig, get_provider
from omicverse.utils.ovagent.context_budget import MODEL_CONTEXT_WINDOWS

BASE_URL = "https://api.trustedrouter.com/v1"


@pytest.mark.parametrize(
    "model, wire_model",
    [
        ("trustedrouter/z-ai/glm-5.3", "z-ai/glm-5.3"),
        # Any other catalog id works without being listed.
        ("trustedrouter/qwen/qwen3-coder-next", "qwen/qwen3-coder-next"),
        # Upstream vendor prefixes are only stripped once.
        ("trustedrouter/deepseek/deepseek-v4.1-flash", "deepseek/deepseek-v4.1-flash"),
        # TrustedRouter's own routes keep their namespace on the wire.
        ("trustedrouter/confidential", "trustedrouter/confidential"),
    ],
)
def test_model_routing_and_wire_name(monkeypatch, model, wire_model):
    monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "test-key")
    assert ModelConfig.get_provider_from_model(model) == "trustedrouter"
    assert ModelConfig.get_endpoint_for_model(model) == BASE_URL
    assert ModelConfig.validate_model_setup(model)[0]

    backend = OmicVerseLLMBackend(system_prompt="sys", model=model)
    assert backend.config.provider == "trustedrouter"
    assert backend._wire_model_name() == wire_model


def test_missing_key_names_the_env_var(monkeypatch):
    monkeypatch.delenv("TRUSTEDROUTER_API_KEY", raising=False)
    ok, message = ModelConfig.validate_model_setup("trustedrouter/z-ai/glm-5.3")
    assert not ok
    assert "TRUSTEDROUTER_API_KEY" in message


def test_chat_request_goes_to_trustedrouter(monkeypatch):
    message = types.SimpleNamespace(content="ok", tool_calls=None)
    response = types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)], usage=None)
    client = Mock()
    client.chat.completions.create.return_value = response
    openai_class = Mock(return_value=client)
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=openai_class))

    backend = OmicVerseLLMBackend(
        system_prompt="sys", model="trustedrouter/z-ai/glm-5.3", api_key="test-key"
    )
    assert backend._run_sync("hi") == "ok"
    assert openai_class.call_args.kwargs["base_url"] == BASE_URL
    assert openai_class.call_args.kwargs["api_key"] == "test-key"
    assert client.chat.completions.create.call_args.kwargs["model"] == "z-ai/glm-5.3"


def test_jarvis_lists_match_the_registry():
    bundled = get_provider("trustedrouter").models
    assert "trustedrouter" in _PROVIDER_ORDER
    assert _PROVIDER_MODEL_CHOICES["trustedrouter"] == list(bundled)
    assert model_registry._FALLBACK_PROVIDER_MODELS["trustedrouter"] == bundled
    assert set(bundled) <= set(MODEL_CONTEXT_WINDOWS)


def test_live_models_are_namespaced_with_bundled_first(monkeypatch):
    payload = {
        "data": [
            {"id": "acme/model-a"},
            {"id": "z-ai/glm-5.3"},
            {"id": "trustedrouter/confidential"},
            {"id": "acme/text-embedding"},
        ]
    }
    monkeypatch.setattr(model_registry, "_request_json", lambda *a, **k: payload)
    models = model_registry.discover_provider_models("trustedrouter", api_key="test-key")
    assert list(models) == [
        "trustedrouter/confidential",
        "trustedrouter/z-ai/glm-5.3",
        "trustedrouter/acme/model-a",
    ]
    assert {model_registry.provider_from_model(m) for m in models} == {"trustedrouter"}
