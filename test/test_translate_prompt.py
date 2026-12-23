from unittest.mock import MagicMock

import pytest

from ovos_gguf_plugin.translate import GGUFTextTranslator


def _prompt(target, source=None):
    llama = MagicMock()
    llama.create_chat_completion.return_value = {"choices": [{"message": {"content": "ok"}}]}
    GGUFTextTranslator(gguf_engine=llama).translate("hello", target=target, source=source)
    return llama.create_chat_completion.call_args.kwargs["messages"][-1]["content"]


@pytest.mark.parametrize("tag, name", [
    ("es", "Spanish"),
    ("pt-br", "Portuguese (Brazil)"),
    ("zh-Hant", "Chinese (Traditional)"),
])
def test_prompt_has_the_target_name(tag, name):
    assert f"into {name}." in _prompt(target=tag)


def test_prompt_has_both_names():
    prompt = _prompt(target="es-ES", source="en-US")
    assert "from English (United States) into Spanish (Spain)." in prompt


def test_language_without_a_name_keeps_its_tag():
    assert "from xx into qaa." in _prompt(target="qaa", source="xx")
