# ovos-gguf-plugin
<!-- agent-hint
covers: what the plugin provides, install, the mycroft.conf block, the main config keys, one chat example
source: pyproject.toml, ovos_gguf_plugin/chat.py, ovos_gguf_plugin/translate.py, ovos_gguf_plugin/dialog_transformers.py, examples/chat_example.py
generated: no
verify: python3 docs/check_examples.py
see: docs/index.md
-->

This [OpenVoiceOS](https://github.com/OpenVoiceOS) plugin runs GGUF language models on your own device with `llama-cpp-python`. It gives a chat engine, a summarizer, a translator, a language detector, a dialog transformer and a text embedder.

## Install

```bash
uv pip install --prerelease=allow ovos-gguf-plugin "ovos-plugin-manager>=2.7.0a1"
```

- PyPI has only prereleases of `ovos-gguf-plugin`, so the command permits prereleases with `--prerelease=allow`.
- The package does not import with an `ovos-plugin-manager` older than 2.7.0a1. The package metadata permits an older one ([issue 50](https://github.com/OpenVoiceOS/ovos-gguf-plugin/issues/50)), so the command names the version.
- PyPI has `llama-cpp-python` as source code only, so the install compiles it. Install a C and C++ compiler first.

Install the package in the environment that runs OpenVoiceOS, then restart OpenVoiceOS.

## What you get

<!-- table: entry-points -->
| Entry point group | Plugin name | Class |
|---|---|---|
| `opm.agents.chat` | `ovos-chat-gguf-plugin` | `GGUFChatEngine` |
| `opm.agents.summarizer` | `ovos-summarizer-gguf-plugin` | `GGUFSummarizer` |
| `opm.lang.translate` | `ovos-translate-gguf-plugin` | `GGUFTextTranslator` |
| `opm.lang.detect` | `ovos-lang-detect-gguf-plugin` | `GGUFTextLangDetector` |
| `opm.transformer.dialog` | `ovos-dialog-transformer-gguf-plugin` | `GGUFDialogTransformer` |
| `opm.embeddings.text` | `ovos-gguf-embeddings-plugin` | `GGUFEmbeddings` |

## Configuration

This `mycroft.conf` block selects the translator and the language detector, and adds the dialog transformer. Replace each `<model>` with a Hugging Face repo id or with the path of a `.gguf` file.

```json
{
  "language": {
    "translation_module": "ovos-translate-gguf-plugin",
    "detection_module": "ovos-lang-detect-gguf-plugin",
    "ovos-lang-detect-gguf-plugin": {
      "model": "<model>"
    }
  },
  "dialog_transformers": {
    "ovos-dialog-transformer-gguf-plugin": {
      "model": "<model>",
      "rewrite_prompt": "Rewrite in a friendly tone"
    }
  }
}
```

The translator has a default model, a 7B model, so the block gives it none. The chat engine goes in a [persona file](docs/configuration.md#chat-in-a-persona), not in `mycroft.conf`.

These are the main keys of the chat engine. The summarizer, the translator, the language detector and the dialog transformer use the chat engine, and [some of them change a default](docs/configuration.md#defaults-that-each-engine-changes).

<!-- table: readme-keys -->
| Key | Default | Effect |
|---|---|---|
| `model` | required | Hugging Face repo id, or path of a `.gguf` file |
| `remote_filename` | `*Q4_K_M.gguf` | Selects the file in a Hugging Face repo |
| `n_gpu_layers` | `0` | Layers on the GPU, `-1` for all |
| `max_tokens` | none | Limit of the answer length |
| `system_prompt` | none | Instruction for the model |

The plugin does not set the context size of the model, so the space for a conversation is small. See [context window](docs/configuration.md#context-window).

## Example

```python
from ovos_gguf_plugin.chat import GGUFChatEngine
from ovos_plugin_manager.templates.agents import AgentMessage, MessageRole

engine = GGUFChatEngine({"model": "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
                         "remote_filename": "*Q4_K_M.gguf"})
messages = [AgentMessage(role=MessageRole.USER, content="tell me a joke about aliens")]
for sentence in engine.stream_sentences(messages):
    print(sentence)
```

The first run downloads the model file from Hugging Face. The script prints the answer one sentence at a time, and the text depends on the model. The [`examples/`](examples/) folder has a script for [chat](examples/chat_example.py), [embeddings](examples/embeddings_example.py), [language detection](examples/lang_detect_example.py), [summarization](examples/summarize_example.py) and [translation](examples/translate_example.py).

## Documentation

| Page | What you get there |
|---|---|
| [Configuration](docs/configuration.md) | Every key, the persona file, the context window, GPU build |
| [Use from Python](docs/python.md) | Classes, methods and examples |
| [Models](docs/models.md) | Embedding model names and the models that the code uses |
| [Prompts and languages](docs/localization.md) | The prompt files and how to add a language |
| [OVOS technical manual: GGUF plugin](https://openvoiceos.github.io/beta-technical-manual/gguf-plugin/) | The plugin in the context of OpenVoiceOS |

## Credits

Originally developed by [TigreGótico](https://tigregotico.pt) for [OpenVoiceOS](https://openvoiceos.org),
sponsored by VisioLab. Modernized under the [NGI0 Commons Fund](https://nlnet.nl/commonsfund) / [NLnet](https://nlnet.nl).

![VisioLab](https://github.com/user-attachments/assets/809588a2-32a2-406c-98c0-f88bf7753cb4)

> This work was sponsored by VisioLab, part of [Royal Dutch Visio](https://visio.org/). Royal Dutch Visio is a Dutch test, education, and research center for assistive technology for blind and visually impaired people and professionals. It explores technology such as voice, VR, and AI, and shares the resulting knowledge and expertise with everyone.

[![NGI0 Commons Fund](./ngi.png)](https://nlnet.nl/project/OpenVoiceOS)

This project was funded through the [NGI0 Commons Fund](https://nlnet.nl/commonsfund),
a fund established by [NLnet](https://nlnet.nl) with financial support from the
European Commission's [Next Generation Internet](https://ngi.eu) programme, under
the aegis of [DG Communications Networks, Content and Technology](https://commission.europa.eu/about-european-commission/departments-and-executive-agencies/communications-networks-content-and-technology_en)
under grant agreement No [101135429](https://cordis.europa.eu/project/id/101135429).

## License

MIT. See [LICENSE](LICENSE).
