"""CellMatch request contracts without downloading an encoder or calling an API."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from omicverse.single._cellmatch import CellOntologyMapper


@pytest.fixture
def mapper(monkeypatch):
    client = Mock()
    client.chat.completions.create.return_value.choices = [
        SimpleNamespace(message=SimpleNamespace(content=(
            '{"expanded_name":"T cell","selected_rank":1,'
            '"selected_label":"T cell","selected_cell_type":"T cell"}'
        )))
    ]
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=Mock(return_value=client)))
    return CellOntologyMapper.__new__(CellOntologyMapper)


def test_openai_default_all_requests(mapper):
    assert mapper.setup_llm_expansion(api_key="test", cache_file=None)
    mapper._call_llm_for_expansion("TC")
    candidates = [{"label": "T cell", "cell_type": "T cell", "similarity": 0.9, "info": {}}]
    assert mapper._call_llm_for_selection("TC", candidates)["selected_rank"] == 1
    assert mapper._call_llm_for_taxonomy_selection("TC", candidates)["selected_rank"] == 1
    calls = mapper.llm_client.chat.completions.create.call_args_list
    assert len(calls) == 3
    for call, limit in zip(calls, [300, 400, 400]):
        assert call.kwargs["model"] == "gpt-5.6-terra"
        assert call.kwargs["max_completion_tokens"] == limit
        assert call.kwargs["reasoning_effort"] == "none"
        assert "max_tokens" not in call.kwargs and "temperature" not in call.kwargs


def test_custom_endpoint_overrides(mapper):
    extra = {"temperature": 0.2, "max_tokens": 512}
    assert mapper.setup_llm_expansion(api_type="custom_openai", base_url="https://example.org/v1",
                                      model="local", extra_params=extra, cache_file=None)
    mapper._call_llm_for_expansion("TC")
    params = mapper.llm_client.chat.completions.create.call_args.kwargs
    assert params["model"] == "local"
    assert params["temperature"] == 0.2 and params["max_tokens"] == 512
    assert "max_completion_tokens" not in params


def test_sdk_request_with_legacy_limit(monkeypatch):
    import json

    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": "ok"}}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        client = openai.OpenAI(api_key="test", http_client=http)
        monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: client)
        mapper = CellOntologyMapper.__new__(CellOntologyMapper)
        extra = {"max_tokens": 512, "reasoning_effort": "low"}
        assert mapper.setup_llm_expansion(api_key="test", cache_file=None, extra_params=extra)
        assert mapper._chat_content("TC", 300) == "ok"
        assert requests[0]["max_completion_tokens"] == 512
        assert requests[0]["reasoning_effort"] == "low"
        assert "max_tokens" not in requests[0]
        assert extra == {"max_tokens": 512, "reasoning_effort": "low"}
