# Configuration
<!-- agent-hint
covers: config keys and defaults of each engine, persona file, context window, GPU build
source: ovos_gguf_plugin/chat.py, ovos_gguf_plugin/summarizer.py, ovos_gguf_plugin/translate.py, ovos_gguf_plugin/dialog_transformers.py, ovos_gguf_plugin/embeddings.py
generated: no
verify: python3 docs/check_examples.py
see: python.md, models.md
-->

This page gives every config key of the plugin, and where to write it.

## Where each engine takes its keys

| Engine | Place |
|---|---|
| Chat | The [persona file](#chat-in-a-persona), under `ovos-chat-gguf-plugin` |
| Translator | `mycroft.conf`, `language`, under `ovos-translate-gguf-plugin` |
| Language detector | `mycroft.conf`, `language`, under `ovos-lang-detect-gguf-plugin` |
| Dialog transformer | `mycroft.conf`, `dialog_transformers`, under `ovos-dialog-transformer-gguf-plugin` |
| Summarizer, text embedder | The dict that the calling code [gives to the class](python.md) |

The [README](../README.md#configuration) shows the `mycroft.conf` block.

## Keys of the chat engine

The summarizer, the translator, the language detector and the dialog transformer load the model through `GGUFChatEngine`. These keys apply to all five. `end_markers` and `drop_incomplete_sentences` act only on the streaming methods.

<!-- table: chat-keys -->
| Key | Default | Effect |
|---|---|---|
| `model` | required | Path of a `.gguf` file. Any other value is a Hugging Face repo id |
| `remote_filename` | `*Q4_K_M.gguf` | Glob that selects the file in a Hugging Face repo |
| `n_gpu_layers` | `0` | Layers on the GPU, `-1` for all |
| `chat_format` | none | Chat format name that goes to llama.cpp |
| `verbose` | `true` | llama.cpp log output |
| `max_tokens` | none | Value that goes to llama.cpp as the limit of the answer length |
| `system_prompt` | none | Instruction for the model |
| `allow_system_prompts` | `false` | Keeps the system messages of the caller |
| `end_markers` | `END_MARKERS` | Chat template markers that the streaming methods remove |
| `drop_incomplete_sentences` | `true` | `stream_sentences` drops an unfinished last sentence |

With a path in `model`, the plugin makes no request to Hugging Face.

### System messages

With `allow_system_prompts` set to `false`, the engine removes each system message of the caller. Then it adds `system_prompt`, if you set one.

With `true`, the engine keeps the messages and also adds `system_prompt`. When the first message is a system message, the engine joins the two texts.

Keep `false` for the summarizer, the translator, the language detector and the dialog transformer. With `true`, those engines send their system prompt two times.

### End markers and unfinished sentences

`END_MARKERS` is `<|im_end|>`, `<|endoftext|>`, `<|eot_id|>`, `<|end|>` and `</s>`. `stream_tokens` and `stream_sentences` remove these strings from the answer. `continue_chat` does not remove them. The summarizer, the translator, the language detector and the dialog transformer use `continue_chat`, so a marker can stay in their answers.

Set `end_markers` to a string or a list to use other markers. An empty list stops the removal.

`stream_sentences` drops a last sentence that has no end punctuation, unless it is the only text of the answer.

## Defaults that each engine changes

<!-- table: overrides -->
| Engine | Key | Default |
|---|---|---|
| `GGUFSummarizer` | `system_prompt` | `summarize_system` prompt |
| `GGUFSummarizer` | `prompt_template` | none |
| `GGUFTextTranslator` | `system_prompt` | `translate_system` prompt |
| `GGUFTextTranslator` | `model` | `TheBloke/TowerInstruct-7B-v0.1-GGUF` |
| `GGUFTextTranslator` | `remote_filename` | `*Q4_K_M.gguf` |
| `GGUFTextTranslator` | `n_gpu_layers` | `-1` |
| `GGUFTextLangDetector` | `system_prompt` | `detect_system` prompt |
| `GGUFTextLangDetector` | `remote_filename` | `*Q4_K_M.gguf` |
| `GGUFTextLangDetector` | `n_gpu_layers` | `-1` |
| `GGUFDialogTransformer` | `system_prompt` | `dialog_transform_system` prompt |
| `GGUFDialogTransformer` | `rewrite_prompt` | none |

The [prompt files](localization.md) give the text of each system prompt. Read the license of a model on its Hugging Face page before you use it.

### Summarizer

`prompt_template` replaces the user prompt. Write `{content}` where the document goes. The plugin fills it with Python `str.format`, so write a literal brace two times.

### Translator

With no target language, the translator uses the `lang` of the OVOS configuration. It writes the name of each language into the prompt, for example `Spanish (Spain)` for `es-ES`. A tag with no known name stays a tag.

### Language detector

`detect` gives back the reply of the model, in the standard form of a language tag. The plugin does not check that the reply is a language tag, so test the model that you select.

### Dialog transformer

OVOS loads the transformer only when its name is a key in `dialog_transformers`. It rewrites a sentence only when an instruction exists. The instruction is `prompt` in the message context, or else `rewrite_prompt`. With no instruction, the sentence stays unchanged.

The priority of the transformer is 10. A `priority` config key has no effect.

## Context window

The chat engine does not give `n_ctx` to llama.cpp, and an `n_ctx` key has no effect. The default context size of `llama-cpp-python` applies, not the size that the model declares. The system prompt, the history and the answer share this space.

For a larger window, load the model in Python and give it to the engine:

```python
from llama_cpp import Llama
from ovos_gguf_plugin.chat import GGUFChatEngine

llama = Llama(model_path="/path/to/model.gguf", n_ctx=4096)
engine = GGUFChatEngine(gguf_engine=llama)
```

## Chat in a persona

The stable release of `ovos-persona` does not load chat engine plugins, so install the prerelease:

```bash
uv pip install --prerelease=allow ovos-persona
```

Save this file as `~/.config/ovos_persona/local-assistant.json`:

```json
{
  "name": "Local Assistant",
  "handlers": ["ovos-chat-gguf-plugin"],
  "ovos-chat-gguf-plugin": {
    "model": "<model>",
    "system_prompt": "You are a helpful voice assistant."
  }
}
```

Write `system_prompt` in this block. The engine removes a system message that the persona memory adds, unless `allow_system_prompts` is `true`.

To serve the same file over HTTP, install [`ovos-persona-server`](https://github.com/OpenVoiceOS/ovos-persona-server) with the same option. Then run this command:

```bash
ovos-persona-server --persona ~/.config/ovos_persona/local-assistant.json
```

The chat engine does not call tools.

## Keys of the text embedder

<!-- table: embeddings-keys -->
| Key | Default | Effect |
|---|---|---|
| `model` | `labse` | [Model name](models.md#embedding-model-names), Hugging Face repo id, or path of a `.gguf` file |
| `remote_filename` | `*Q4_K_M.gguf` | Selects the file, only with a repo id |
| `n_gpu_layers` | `0` | Layers on the GPU, `-1` for all |
| `verbose` | `false` | llama.cpp log output |

Every key other than `model` and `remote_filename` goes to `llama_cpp.Llama`, so `n_ctx` works here.

If the model does not load, the plugin logs the error, and `get_embeddings` raises `RuntimeError`. When Hugging Face answers with a rate limit (HTTP 429), the plugin raises that error at load time.

## GPU

To use an NVIDIA GPU, build `llama-cpp-python` again with CUDA:

```bash
CMAKE_ARGS="-DGGML_CUDA=on" uv pip install --reinstall-package llama-cpp-python --no-cache llama-cpp-python
```

Then set `n_gpu_layers`.

---
[Home](index.md) · [Next →](python.md)
