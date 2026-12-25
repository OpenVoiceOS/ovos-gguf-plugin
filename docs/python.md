# Use from Python
<!-- agent-hint
covers: classes, method signatures, load by plugin name, model sharing
source: ovos_gguf_plugin/chat.py, ovos_gguf_plugin/summarizer.py, ovos_gguf_plugin/translate.py, ovos_gguf_plugin/dialog_transformers.py, ovos_gguf_plugin/embeddings.py, examples/
generated: no
verify: python3 docs/check_examples.py
see: configuration.md, models.md
-->

This page shows how to call each engine from your own code. The [configuration page](configuration.md) gives the keys.

## Classes and methods

<!-- table: methods -->
| Class | Module | Methods |
|---|---|---|
| `GGUFChatEngine` | `ovos_gguf_plugin.chat` | `continue_chat(messages, session_id='default', lang=None, units=None, tools=None)`, `stream_tokens(messages, session_id='default', lang=None, units=None)`, `stream_sentences(messages, session_id='default', lang=None, units=None)` |
| `GGUFSummarizer` | `ovos_gguf_plugin.summarizer` | `summarize(document, lang=None)` |
| `GGUFTextTranslator` | `ovos_gguf_plugin.translate` | `translate(text, target=None, source=None)` |
| `GGUFTextLangDetector` | `ovos_gguf_plugin.translate` | `detect(text)`, `detect_probs(text)` |
| `GGUFDialogTransformer` | `ovos_gguf_plugin.dialog_transformers` | `transform(dialog, context=None)` |
| `GGUFEmbeddings` | `ovos_gguf_plugin.embeddings` | `get_embeddings(text)` |

Each class takes `config` and `gguf_engine`. `GGUFDialogTransformer` takes `name` and `priority` first, so always write `config=` for it.

The chat engine does not use its `session_id`, `lang`, `units` and `tools` arguments. With `allow_system_prompts` set to `true` and a `system_prompt`, the engine changes the message list that you give it, so give it a copy.

## Summarize

```python
from ovos_gguf_plugin.summarizer import GGUFSummarizer

summarizer = GGUFSummarizer({"model": "Qwen/Qwen2-0.5B-Instruct-GGUF",
                             "remote_filename": "*q8_0.gguf"})
print(summarizer.summarize("Long document text goes here ... " * 20))
```

## Translate and detect

```python
from ovos_gguf_plugin.translate import GGUFTextLangDetector, GGUFTextTranslator

translator = GGUFTextTranslator()  # the default model
print(translator.translate("the easiest way to contribute is to help with translations",
                           target="es-es"))

detector = GGUFTextLangDetector({"model": "Qwen/Qwen2-0.5B-Instruct-GGUF",
                                 "remote_filename": "*q8_0.gguf"})
print(detector.detect("you can help without any programming knowledge"))
```

`detect_probs` gives the detected tag with a probability of 1.0, or an empty dict.

## Rewrite a sentence

```python
from ovos_gguf_plugin.dialog_transformers import GGUFDialogTransformer

transformer = GGUFDialogTransformer(config={"model": "Qwen/Qwen2-0.5B-Instruct-GGUF",
                                            "remote_filename": "*q8_0.gguf",
                                            "rewrite_prompt": "Rewrite in a formal tone"})
dialog, context = transformer.transform("gonna grab some food real quick")
print(dialog)
```

## Text embeddings

```python
from ovos_gguf_plugin.embeddings import GGUFEmbeddings

embedder = GGUFEmbeddings({"model": "all-MiniLM-L6-v2"})
vector = embedder.get_embeddings("the quick brown fox")
print(len(vector))
```

`get_embeddings` gives a numpy array. For this model its length is 384.

To store the vectors, use a vector database plugin such as [ovos-chromadb-embeddings-plugin](https://github.com/OpenVoiceOS/ovos-chromadb-embeddings-plugin) or [ovos-qdrant-embeddings-plugin](https://github.com/OpenVoiceOS/ovos-qdrant-embeddings-plugin).

## Load by plugin name

The plugin manager loads each class by its [plugin name](../README.md#what-you-get):

```python
from ovos_plugin_manager.agents import load_chat_plugin
from ovos_plugin_manager.embeddings import load_text_embeddings_plugin

ChatClass = load_chat_plugin("ovos-chat-gguf-plugin")
EmbedderClass = load_text_embeddings_plugin("ovos-gguf-embeddings-plugin")
```

## Share one model

Each engine loads its own model. To load a model one time, give the same `llama_cpp.Llama` object to the engines:

```python
from llama_cpp import Llama
from ovos_gguf_plugin.summarizer import GGUFSummarizer
from ovos_gguf_plugin.translate import GGUFTextTranslator

llama = Llama(model_path="/path/to/model.gguf", n_ctx=4096)
summarizer = GGUFSummarizer(gguf_engine=llama)
translator = GGUFTextTranslator(gguf_engine=llama)
```

A `Llama` for `GGUFEmbeddings` must be made with `embedding=True`.

---
[← Prev](configuration.md) · [Home](index.md) · [Next →](models.md)
