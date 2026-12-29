"""Exercise the SDK's JSON requests locally, with no API key or encoder download."""
import json

import httpx
import openai
import pytest

from omicverse.single._cellmatch import CellOntologyMapper


@pytest.fixture
def mapper_and_requests(monkeypatch):
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        result = {"primary_expansion": "T cell", "selected_rank": 1,
                  "selected_label": "T cell", "selected_cell_type": "T cell"}
        message = {"role": "assistant", "content": json.dumps(result)}
        return httpx.Response(200, json={
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}]
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        client = openai.OpenAI
        monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: client(http_client=http, **kwargs))
        yield CellOntologyMapper(), requests


def test_openai_default_all_requests(mapper_and_requests):
    mapper, requests = mapper_and_requests
    assert mapper.setup_llm_expansion(api_key="test", cache_file=None)
    assert mapper.expand_abbreviations(["TC"], force_expand=True) == {"TC": "T cell"}
    candidates = [{"label": "T cell", "cell_type": "T cell", "similarity": 0.9, "info": {}}]
    assert mapper._call_llm_for_selection("TC", candidates)["selected_rank"] == 1
    assert mapper._call_llm_for_taxonomy_selection("TC", candidates)["selected_rank"] == 1
    assert len(requests) == 3
    for body, limit in zip(requests, [300, 400, 400]):
        assert body["model"] == "gpt-5.6-terra"
        assert body["max_completion_tokens"] == limit
        assert body["reasoning_effort"] == "none"
        assert "max_tokens" not in body and "temperature" not in body


def test_custom_endpoint_overrides(mapper_and_requests):
    mapper, requests = mapper_and_requests
    assert mapper.setup_llm_expansion(
        api_type="custom_openai", api_key="test", base_url="https://example.org/v1",
        model="local", extra_params={"temperature": 0.2, "max_tokens": 512}, cache_file=None,
    )
    assert str(mapper.llm_client.base_url).rstrip("/") == "https://example.org/v1"
    assert mapper.expand_abbreviations(["TC"], force_expand=True) == {"TC": "T cell"}
    assert requests[0]["model"] == "local"
    assert requests[0]["temperature"] == 0.2 and requests[0]["max_tokens"] == 512
    assert "max_completion_tokens" not in requests[0]


def test_openai_overrides_do_not_mutate_input(mapper_and_requests):
    mapper, requests = mapper_and_requests
    extra = {"max_tokens": 512, "reasoning_effort": "low", "extra_body": {"store": False}}
    assert mapper.setup_llm_expansion(api_key="test", cache_file=None, extra_params=extra)
    assert mapper.expand_abbreviations(["TC"], force_expand=True) == {"TC": "T cell"}
    assert requests[0]["max_completion_tokens"] == 512
    assert requests[0]["reasoning_effort"] == "low"
    assert requests[0]["store"] is False
    assert "max_tokens" not in requests[0]
    assert extra == {"max_tokens": 512, "reasoning_effort": "low", "extra_body": {"store": False}}


@pytest.mark.parametrize("extra", [{"max_completion_tokens": 600}, {"extra_body": {"max_tokens": 600}}])
def test_explicit_openai_model_and_completion_budget(mapper_and_requests, extra):
    mapper, requests = mapper_and_requests
    assert mapper.setup_llm_expansion(
        api_key="test", model="gpt-5-test-deployment", cache_file=None,
        extra_params=extra,
    )
    assert mapper.expand_abbreviations(["TC"], force_expand=True) == {"TC": "T cell"}
    assert requests[0]["model"] == "gpt-5-test-deployment"
    assert requests[0]["max_completion_tokens"] == 600
    assert "max_tokens" not in requests[0]
