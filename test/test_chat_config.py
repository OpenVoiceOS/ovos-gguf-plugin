"""Model options and message handling of GGUFChatEngine. The model is a stub."""
from unittest.mock import MagicMock, patch

import pytest
from ovos_plugin_manager.templates.agents import AgentMessage, MessageRole

from ovos_gguf_plugin.chat import GGUFChatEngine


@pytest.fixture(params=["local file", "hub"])
def model_options(request, tmp_path):
    """Return a function that gives the options with which the model is loaded."""
    path = tmp_path / "model.gguf"
    path.touch()

    def load(**config):
        model = str(path) if request.param == "local file" else "org/repo"
        with patch("ovos_gguf_plugin.chat.Llama") as llama:
            GGUFChatEngine({"model": model, **config})
        return (llama if request.param == "local file" else llama.from_pretrained).call_args.kwargs

    return load


def test_the_context_size_comes_from_the_config(model_options):
    assert model_options(n_ctx=8192)["n_ctx"] == 8192


def test_the_default_context_size_holds_a_conversation(model_options):
    assert model_options()["n_ctx"] == 4096


@pytest.mark.parametrize("roles", [
    [MessageRole.USER],
    [MessageRole.SYSTEM, MessageRole.USER],
])
def test_the_messages_of_the_caller_do_not_change(roles):
    engine = GGUFChatEngine({"system_prompt": "You are Bob.", "allow_system_prompts": True},
                            gguf_engine=MagicMock())
    messages = [AgentMessage(role=role, content=role.value) for role in roles]
    first = engine.validate_messages(messages)
    assert [m.role for m in messages] == roles
    assert [m.content for m in messages] == [role.value for role in roles]
    assert engine.validate_messages(messages) == first
