"""Vision description of visual pages, with fake clients and no network."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from PIL import Image

from atlas_rag.config.settings import Settings
from atlas_rag.ingestion.vision import (
    SchemaDescription,
    VisionError,
    describe_schema,
)

if TYPE_CHECKING:
    from pathlib import Path


class _Block:
    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)


class _Usage:
    input_tokens = 10
    output_tokens = 20


class _Response:
    def __init__(self, content: list[Any]) -> None:
        self.content = content
        self.usage = _Usage()


class _FakeMessages:
    def __init__(self, response: _Response) -> None:
        self._response = response
        self.last_kwargs: dict[str, Any] | None = None

    def create(self, **kwargs: Any) -> _Response:
        self.last_kwargs = kwargs
        return self._response


class _FakeClient:
    def __init__(self, response: _Response) -> None:
        self.messages = _FakeMessages(response)


def _png(tmp_path: Path) -> Path:
    p = tmp_path / "plan.png"
    Image.new("RGB", (64, 48), "white").save(p)
    return p


def _settings() -> Settings:
    return Settings(anthropic_api_key="sk-test")


# --- to_embedding_text ---


def test_to_embedding_text_includes_dims_and_material() -> None:
    desc = SchemaDescription(
        designation="Cage lombaire",
        drawing_reference="DRW-2023-0184",
        material="Titane Ti-6Al-4V ELI (ISO 5832-3)",
        principal_dimensions=["22.000 +0.010/-0.010", "14.000 +0.005/-0.005"],
        standards=["ISO 13485", "ASTM F86"],
        summary="Cage lombaire intersomatique en titane.",
    )
    text = desc.to_embedding_text()
    assert "reference DRW-2023-0184" in text
    assert "22.000 +0.010/-0.010" in text
    assert "Titane Ti-6Al-4V ELI" in text
    assert "ISO 13485" in text


def test_to_embedding_text_empty_is_blank() -> None:
    assert SchemaDescription().to_embedding_text() == ""


# --- describe_schema, Anthropic client ---


def test_describe_schema_parses_tool_use(tmp_path: Path) -> None:
    tool_block = _Block(
        type="tool_use",
        name="record_schema_description",
        input={
            "designation": "Platine horlogère",
            "drawing_reference": "DRW-2025-0101",
            "principal_dimensions": ["Ø 12.000 H7"],
            "standards": ["ISO 2768-mK"],
            "summary": "Platine laiton fraisée 5 axes.",
        },
    )
    client = _FakeClient(_Response([tool_block]))
    desc = describe_schema(_png(tmp_path), _settings(), client=client)
    assert desc.designation == "Platine horlogère"
    assert desc.principal_dimensions == ["Ø 12.000 H7"]
    # Forced tool choice was requested.
    assert client.messages.last_kwargs is not None
    assert client.messages.last_kwargs["tool_choice"]["name"] == "record_schema_description"
    assert client.messages.last_kwargs["temperature"] == 0.0


def test_describe_schema_falls_back_to_json_text(tmp_path: Path) -> None:
    text_block = _Block(
        type="text",
        text='Voici: {"summary": "Plan brut", "views": ["face"]} fin.',
    )
    client = _FakeClient(_Response([text_block]))
    desc = describe_schema(_png(tmp_path), _settings(), client=client)
    assert desc.summary == "Plan brut"
    assert desc.views == ["face"]


def test_describe_schema_sends_page_text_as_a_text_block(tmp_path: Path) -> None:
    tool_block = _Block(
        type="tool_use",
        name="record_schema_description",
        input={"summary": "ok"},
    )
    client = _FakeClient(_Response([tool_block]))
    describe_schema(_png(tmp_path), _settings(), client=client, page_text="Opération 40")
    blocks = client.messages.last_kwargs["messages"][0]["content"]
    texts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
    assert any("Opération 40" in t for t in texts)


# --- describe_schema, OpenAI-compatible server ---


def _openai_compatible_settings(**overrides: Any) -> Settings:
    from pydantic import SecretStr

    base: dict[str, Any] = {
        "vision_provider": "openai_compatible",
        "vision_base_url": "https://vision.example/v1",
        "vision_model": "google/gemma-4-31B-it",
        "vision_api_key": SecretStr("test-key"),
    }
    base.update(overrides)
    return Settings(**base)


def test_both_providers_share_one_tool_definition() -> None:
    from atlas_rag.ingestion.vision import _TOOL_SCHEMA, _openai_tool_schema

    tool = _openai_tool_schema()
    assert tool["type"] == "function"
    assert tool["function"]["name"] == _TOOL_SCHEMA["name"]
    assert tool["function"]["description"] == _TOOL_SCHEMA["description"]
    assert tool["function"]["parameters"] is _TOOL_SCHEMA["input_schema"]


def test_openai_compatible_path_parses_a_tool_call(tmp_path: Path, monkeypatch: Any) -> None:
    import json

    import httpx

    sent: dict[str, Any] = {}

    class _HttpResponse:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "arguments": json.dumps(
                                            {
                                                "summary": "Plan d'appartement T2.",
                                                "principal_dimensions": [
                                                    "Séjour (largeur) : 6,09 m"
                                                ],
                                            }
                                        )
                                    }
                                }
                            ]
                        }
                    }
                ],
                "usage": {"prompt_tokens": 1032, "completion_tokens": 488},
            }

    def _post(url: str, **kwargs: Any) -> _HttpResponse:
        sent["url"] = url
        sent["headers"] = kwargs.get("headers")
        sent["json"] = kwargs.get("json")
        return _HttpResponse()

    monkeypatch.setattr(httpx, "post", _post)

    description = describe_schema(_png(tmp_path), _openai_compatible_settings())

    assert description.principal_dimensions == ["Séjour (largeur) : 6,09 m"]
    assert sent["url"] == "https://vision.example/v1/chat/completions"
    assert sent["headers"] == {"Authorization": "Bearer test-key"}
    assert sent["json"]["model"] == "google/gemma-4-31B-it"

    # A local server asks for no key: none must be sent, not an empty Bearer.
    from pydantic import SecretStr

    local = _openai_compatible_settings(
        vision_base_url="http://localhost:11434/v1/", vision_api_key=SecretStr("")
    )
    describe_schema(_png(tmp_path), local)
    assert sent["url"] == "http://localhost:11434/v1/chat/completions"
    assert sent["headers"] == {}
    assert sent["json"]["model"] == "google/gemma-4-31B-it"
    # The tool call is forced: an open model otherwise answers in prose.
    assert sent["json"]["tool_choice"]["function"]["name"] == "record_schema_description"


def test_missing_tool_call_error_quotes_the_model_reply(tmp_path: Path, monkeypatch: Any) -> None:
    import httpx

    from atlas_rag.ingestion.vision import VisionError

    refusal = "I cannot fulfill this request. The provided image is not a technical drawing."

    class _HttpResponse:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"choices": [{"message": {"content": refusal}}], "usage": {}}

    monkeypatch.setattr(httpx, "post", lambda *_a, **_kw: _HttpResponse())

    try:
        describe_schema(_png(tmp_path), _openai_compatible_settings())
    except VisionError as exc:
        assert "did not call the tool" in str(exc)
        assert refusal in str(exc)
    else:
        raise AssertionError("a missing tool call must raise")


def test_system_prompt_claims_no_domain_and_forbids_refusal() -> None:
    """A prompt that claims a speciality makes the model refuse other pages."""
    from atlas_rag.ingestion.vision import _VISION_SYSTEM

    assert "You are an expert" not in _VISION_SYSTEM
    assert "machining" not in _VISION_SYSTEM.lower()
    assert "Never refuse a page" in _VISION_SYSTEM


def test_system_prompt_asks_for_the_language_of_the_page() -> None:
    from atlas_rag.ingestion.vision import _TOOL_SCHEMA, _VISION_SYSTEM

    assert "Write in the language of the page" in _VISION_SYSTEM
    summary = _TOOL_SCHEMA["input_schema"]["properties"]["summary"]
    assert "language of the page" in summary["description"]


def test_incomplete_openai_compatible_settings_name_what_is_missing(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Settings are passed explicitly so the result does not depend on the environment."""
    import httpx

    from atlas_rag.ingestion.vision import VisionError

    def _forbidden(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("no request may be sent without a base URL and a model")

    monkeypatch.setattr(httpx, "post", _forbidden)

    settings = Settings(vision_provider="openai_compatible", vision_base_url="", vision_model="")
    try:
        describe_schema(_png(tmp_path), settings)
    except VisionError as exc:
        assert "VISION_BASE_URL" in str(exc)
        assert "VISION_MODEL" in str(exc)
    else:
        raise AssertionError("an incomplete configuration must raise")


def test_explicit_client_wins_over_the_provider_setting(tmp_path: Path) -> None:
    fake = _FakeClient(
        _Response(
            [
                _Block(
                    type="tool_use",
                    name="record_schema_description",
                    input={"summary": "from the injected client"},
                )
            ]
        )
    )
    description = describe_schema(_png(tmp_path), _openai_compatible_settings(), client=fake)
    assert description.summary == "from the injected client"


def test_openai_compatible_transient_failure_is_retried(tmp_path: Path, monkeypatch: Any) -> None:
    import json

    import httpx

    calls = [0]

    class _HttpResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {"function": {"arguments": json.dumps({"summary": "ok"})}}
                            ]
                        }
                    }
                ],
                "usage": {},
            }

    def _post(*_a: Any, **_kw: Any) -> _HttpResponse:
        calls[0] += 1
        if calls[0] == 1:
            raise httpx.ReadTimeout("model too slow")
        return _HttpResponse()

    monkeypatch.setattr(httpx, "post", _post)
    # No real wait between attempts.
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _s: None)

    description = describe_schema(_png(tmp_path), _openai_compatible_settings())

    assert description.summary == "ok"
    assert calls[0] == 2


# --- context_blocks ---


def test_page_text_is_sent_as_one_block() -> None:
    from atlas_rag.ingestion.vision import context_blocks

    blocks = context_blocks("Opération 40 : perçage Ø6 H7", budget=1500)

    assert len(blocks) == 1
    assert "Opération 40" in blocks[0]


def test_page_text_block_forbids_copying_values() -> None:
    """Text the model did not read in the image must not come back as a reading."""
    from atlas_rag.ingestion.vision import context_blocks

    block = context_blocks("Tolérance ±0,02", budget=1500)[0]

    assert "Do not copy any value" in block
    assert "is not a reading of the image" in block


def test_page_text_is_truncated_to_the_budget() -> None:
    from atlas_rag.ingestion.vision import context_blocks

    block = context_blocks("x" * 10_000, budget=120)[0]

    # Measure the excerpt after the separator, not the preamble.
    excerpt = block.rsplit("\n", 1)[-1]
    assert len(excerpt) == 120
    assert excerpt == "x" * 120


def test_zero_budget_disables_the_page_text_block() -> None:
    from atlas_rag.ingestion.vision import context_blocks

    assert context_blocks("some text", budget=0) == []


def test_no_page_text_gives_no_block() -> None:
    from atlas_rag.ingestion.vision import context_blocks

    assert context_blocks(None, budget=1500) == []
    assert context_blocks("   ", budget=1500) == []


def test_visual_page_limits_have_their_default_values() -> None:
    from atlas_rag.config import Settings

    s = Settings(_env_file=None)

    assert s.ingestion_vision_max_pages == 100
    assert s.ingestion_vision_max_pages > 0
    assert s.ingestion_vision_max_text_chars == 0


# --- A reading that is cut or empty is a failure ---


def test_a_description_cut_at_the_output_limit_is_refused(tmp_path: Path) -> None:
    """Half a bill of materials indexed as the whole page would be a wrong reading."""
    block = _Block(type="tool_use", name="record_schema_description", input={"summary": "Half"})
    response = _Response([block])
    response.stop_reason = "max_tokens"
    with pytest.raises(VisionError, match="cut at the output limit"):
        describe_schema(_png(tmp_path), _settings(), client=_FakeClient(response))


def test_an_empty_description_is_refused(tmp_path: Path) -> None:
    block = _Block(type="tool_use", name="record_schema_description", input={})
    with pytest.raises(VisionError, match="empty description"):
        describe_schema(_png(tmp_path), _settings(), client=_FakeClient(_Response([block])))


def test_an_openai_compatible_description_cut_short_is_refused(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import httpx

    class _HttpResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            call = {"function": {"arguments": '{"summary": "Half'}}
            return {"choices": [{"finish_reason": "length", "message": {"tool_calls": [call]}}]}

    monkeypatch.setattr(httpx, "post", lambda *_a, **_kw: _HttpResponse())
    with pytest.raises(VisionError, match="cut at the output limit"):
        describe_schema(_png(tmp_path), _openai_compatible_settings())


# --- Only a failure that may pass is sent again ---


class _Refused(Exception):
    status_code = 401


class _Overloaded(Exception):
    status_code = 529


@pytest.mark.parametrize(("error", "attempts"), [(_Refused, 1), (_Overloaded, 3)])
def test_only_a_transient_failure_is_sent_again(
    tmp_path: Path, monkeypatch: Any, error: type[Exception], attempts: int
) -> None:
    """A refused key is refused three times: retrying it only makes ingestion wait."""
    calls: list[int] = []

    class _Messages:
        def create(self, **_kwargs: Any) -> Any:
            calls.append(1)
            raise error("no")

    client = _FakeClient(_Response([]))
    client.messages = _Messages()
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _s: None)
    with pytest.raises(VisionError):
        describe_schema(_png(tmp_path), _settings(), client=client)
    assert len(calls) == attempts
