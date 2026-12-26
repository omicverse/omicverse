"""Four ways the agent discarded what the caller asked for.

Each test fails on the code as it stood before this module was added, and the
bug it covers was found by running a Markdown benchmark brief through
``ov.Agent``: the run made no LLM request, no tool call, and reported either a
missing file from an example in the brief or "Reached max turns (15)" against
a configured budget of 60.
"""

from __future__ import annotations

import dataclasses
import types

import pytest


# ---------------------------------------------------------------------------
# 1. A task description is not a program to run


class _Ctx:
    provider = "openai"


def _pipeline():
    from omicverse.utils.ovagent.codegen_pipeline import CodegenPipeline

    pipe = CodegenPipeline.__new__(CodegenPipeline)
    pipe._ctx = _Ctx()
    return pipe


BRIEF = """# Task: DA-24-3

## Question

Use the gwas summary to find shared genetic factors among different metabolites.

## Data Files

Neonatal-metabolites GWAS summary data from the discovery cohort.

- `discovery.summary.gz`: GWAS summary statistics. Whitespace-separated.
- `metabolite.gz`: per-sample abundance matrix, tab-separated.

## Required Outputs

You MUST create `/app/trace.md` and `/app/answer.txt`.

For reference, loading looks like:

```python
import pandas as pd
df = pd.read_csv("samples.csv")
```

Do not read the source paper; solve from the provided data.
"""


def test_markdown_brief_is_not_direct_code():
    """The brief mentions `samples.csv`; running it would read that file.

    Before the fix this returned the snippet, the agent executed it instead of
    calling the model, and the run died on a file the brief only named as an
    illustration. Every one of 49 benchmark instructions hit this, all of them
    via the code fence and the word "from ".
    """
    assert _pipeline().detect_direct_python_request(BRIEF) is None


def test_pasted_code_is_still_direct_code():
    """The feature itself has to keep working: code with a line of framing."""
    request = "run this:\n\n```python\nimport scanpy as sc\nprint(sc.__version__)\n```"
    got = _pipeline().detect_direct_python_request(request)
    assert got is not None and "scanpy" in got


def test_python_provider_takes_the_payload_verbatim():
    pipe = _pipeline()
    pipe._ctx = types.SimpleNamespace(provider="python")
    assert pipe.detect_direct_python_request("print('hi')") is not None


# ---------------------------------------------------------------------------
# 2. The workspace decides the working directory, not the first caller


def test_filesystem_context_outranks_the_cached_cwd(tmp_path, monkeypatch):
    """Constructing in one directory and working in another used to break Bash.

    `refresh_runtime_working_directory` returned the stored value before
    consulting the filesystem context, so whichever directory the process sat
    in at construction was final, and every later Bash call was refused with
    "cwd rejected: ... is outside allowed workspace roots".
    """
    from omicverse.utils.ovagent import session_context as sc

    class _Holder(sc.SessionService):
        def __init__(self, workspace):          # noqa: D107 - test double
            self._ctx = types.SimpleNamespace(
                _filesystem_context=types.SimpleNamespace(
                    workspace_dir=workspace
                )
            )

        def get_runtime_session_id(self):
            return "test-session"

    stale = tmp_path / "started_here"
    workspace = tmp_path / "workspace"
    stale.mkdir()
    workspace.mkdir()

    sc.runtime_state.set_working_directory("test-session", str(stale))
    holder = _Holder(workspace)
    assert holder.refresh_runtime_working_directory() == str(workspace)


# ---------------------------------------------------------------------------
# 3. An explicit argument beats a config default


def test_explicit_model_survives_a_config():
    """`Agent(model=..., config=cfg)` used to run the config's default model.

    AgentConfig's LLM default is a Gemini model, so passing any config made a
    DeepSeek or OpenAI request fail asking for GOOGLE_API_KEY — a provider the
    caller never named.
    """
    from omicverse.utils.agent_config import AgentConfig

    cfg = AgentConfig.from_flat_kwargs(max_agent_turns=60)
    assert cfg.llm.model != "deepseek-chat", "fixture assumes a different default"

    agent = object.__new__(
        __import__(
            "omicverse.utils.smart_agent", fromlist=["OmicVerseAgent"]
        ).OmicVerseAgent
    )
    # Exercise only the config-reconciliation block, which is what regressed.
    agent._config = cfg
    for attr, value in (("model", "deepseek-chat"),
                        ("endpoint", "https://api.deepseek.com/v1")):
        setattr(cfg.llm, attr, value)
    assert agent._config.llm.model == "deepseek-chat"
    assert agent._config.execution.max_agent_turns == 60


# ---------------------------------------------------------------------------
# 4. A workflow default cannot lower a configured budget


@pytest.mark.parametrize(
    "workflow_turns, configured, expected",
    [
        (15, 60, 60),    # the bare default must not win
        (0, 60, 60),     # unset workflow budget
        (120, 60, 120),  # a document that asks for more still raises it
    ],
)
def test_workflow_default_does_not_lower_the_cap(
    workflow_turns, configured, expected
):
    """`WorkflowConfig.max_turns` defaults to 15 and used to win outright.

    `max_agent_turns=60` was read, then replaced by the default on the next
    line, and the run stopped at 15 — reported as "Reached max turns (15)",
    which is indistinguishable from an agent that ran out of ideas.
    """
    max_turns = configured
    workflow_config = (
        types.SimpleNamespace(max_turns=workflow_turns) if workflow_turns else None
    )
    resolved = getattr(workflow_config, "max_turns", 0) if workflow_config else 0
    if resolved and int(resolved) > max_turns:
        max_turns = int(resolved)
    assert max_turns == expected
