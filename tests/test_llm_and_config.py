from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from rag_pdf_assistant.config import Settings
from rag_pdf_assistant.llm import (
    LLM,
    AnthropicLLM,
    BedrockLLM,
    GeminiLLM,
    MissingCredentialsError,
    get_llm,
)


def test_settings_from_env_overrides(monkeypatch):
    monkeypatch.setenv("RAG_TOP_K", "5")
    monkeypatch.setenv("LLM_PROVIDER", "Anthropic")
    monkeypatch.setenv("RAG_PDF_PATH", "docs/other.pdf")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    s = Settings.from_env(load_dotenv_file=False)
    assert s.top_k == 5
    assert s.llm_provider == "anthropic"
    assert s.pdf_path == Path("docs/other.pdf")
    assert s.llm_model is None
    assert s.chunk_size == 500 and s.chunk_overlap == 100  # original project defaults


def test_unknown_provider():
    with pytest.raises(ValueError, match="Unknown LLM provider"):
        get_llm("nope")


@pytest.mark.parametrize(
    ("provider", "env_vars"),
    [
        ("gemini", ["GEMINI_API_KEY"]),
        ("anthropic", ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"]),
        ("bedrock", ["AWS_REGION", "AWS_DEFAULT_REGION"]),
    ],
)
def test_missing_credentials_raise_clear_error(monkeypatch, provider, env_vars):
    for var in env_vars:
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(MissingCredentialsError):
        get_llm(provider)


def test_gemini_adapter_with_mock_client():
    calls = {}

    def generate_content(model, contents):
        calls.update(model=model, contents=contents)
        return SimpleNamespace(text="  hola  ")

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    llm = GeminiLLM(client=client)
    assert isinstance(llm, LLM)
    assert llm.generate("prompt") == "hola"
    assert calls == {"model": GeminiLLM.default_model, "contents": "prompt"}


def _anthropic_client(response):
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        return response

    return SimpleNamespace(messages=SimpleNamespace(create=create)), sent


def test_anthropic_adapter_joins_text_blocks():
    response = SimpleNamespace(
        stop_reason="end_turn",
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text="Answer "),
            SimpleNamespace(type="text", text="[Source 1]"),
        ],
    )
    client, sent = _anthropic_client(response)
    llm = AnthropicLLM(model="claude-test", client=client)
    assert llm.generate("q") == "Answer [Source 1]"
    assert sent["model"] == "claude-test"
    assert sent["messages"] == [{"role": "user", "content": "q"}]


def test_anthropic_adapter_handles_refusal():
    client, _ = _anthropic_client(SimpleNamespace(stop_reason="refusal", content=[]))
    assert "declined" in AnthropicLLM(client=client).generate("q")


def test_bedrock_uses_bedrock_model_id():
    client, sent = _anthropic_client(
        SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="x")])
    )
    BedrockLLM(client=client).generate("q")
    # Bedrock ids are "anthropic.<model>" or a cross-region inference profile such as "eu.anthropic.<model>".
    assert "anthropic." in sent["model"]


def _load_download_script():
    path = Path(__file__).parents[1] / "scripts" / "download_sample.py"
    spec = importlib.util.spec_from_file_location("download_sample", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_download_script_licence_check():
    ds = _load_download_script()
    xml = (
        "<record><title>A RAG\n   Survey</title>"
        "<license>http://creativecommons.org/licenses/by/4.0/</license></record>"
    )
    title, licence = ds.parse_metadata(xml)
    assert title == "A RAG Survey"
    assert ds.is_open_licence(licence)
    assert not ds.is_open_licence("http://arxiv.org/licenses/nonexclusive-distrib/1.0/")
    assert not ds.is_open_licence("http://creativecommons.org/licenses/by-nc-sa/4.0/")
    assert not ds.is_open_licence(None)
