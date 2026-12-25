# Models
<!-- agent-hint
covers: embedding model names, and the models that the code, the examples and the tests use
source: ovos_gguf_plugin/embeddings.py, ovos_gguf_plugin/translate.py, examples/, test/test_e2e.py
generated: no
verify: python3 docs/check_examples.py
see: configuration.md, python.md
-->

This page lists the model names that the text embedder knows, and the models that the repository uses.

A model is a Hugging Face repo id or the path of a `.gguf` file. `remote_filename` selects one file in a repo, for example one quantization. Each model has its own license, so read its Hugging Face page before you use it.

## Embedding model names

Write one of these names as `model` of `GGUFEmbeddings`. The default is `labse`. 25 names are in `GGUFEmbeddings.DEFAULT_MODELS`.

<!-- table: default-models -->
| Name | Hugging Face repo | File |
|---|---|---|
| `all-MiniLM-L6-v2` | [leliuga/all-MiniLM-L6-v2-GGUF](https://huggingface.co/leliuga/all-MiniLM-L6-v2-GGUF) | `all-MiniLM-L6-v2.Q4_K_M.gguf` |
| `all-MiniLM-L12-v2` | [leliuga/all-MiniLM-L12-v2-GGUF](https://huggingface.co/leliuga/all-MiniLM-L12-v2-GGUF) | `all-MiniLM-L12-v2.Q4_K_M.gguf` |
| `multi-qa-MiniLM-L6-cos-v1` | [Felladrin/gguf-multi-qa-MiniLM-L6-cos-v1](https://huggingface.co/Felladrin/gguf-multi-qa-MiniLM-L6-cos-v1) | `multi-qa-MiniLM-L6-cos-v1.Q4_K_M.gguf` |
| `gist-all-minilm-l6-v2` | [afrideva/GIST-all-MiniLM-L6-v2-GGUF](https://huggingface.co/afrideva/GIST-all-MiniLM-L6-v2-GGUF) | `gist-all-minilm-l6-v2.Q4_K_M.gguf` |
| `e5-small-v2` | [ChristianAzinn/e5-small-v2-gguf](https://huggingface.co/ChristianAzinn/e5-small-v2-gguf) | `e5-small-v2.Q4_K_M.gguf` |
| `gte-small` | [ChristianAzinn/gte-small-gguf](https://huggingface.co/ChristianAzinn/gte-small-gguf) | `gte-small.Q4_K_M.gguf` |
| `gte-base` | [ChristianAzinn/gte-base-gguf](https://huggingface.co/ChristianAzinn/gte-base-gguf) | `gte-base.Q4_K_M.gguf` |
| `gte-large` | [ChristianAzinn/gte-large-gguf](https://huggingface.co/ChristianAzinn/gte-large-gguf) | `gte-large.Q4_K_M.gguf` |
| `snowflake-arctic-embed-l` | [ChristianAzinn/snowflake-arctic-embed-l-gguf](https://huggingface.co/ChristianAzinn/snowflake-arctic-embed-l-gguf) | `snowflake-arctic-embed-l--Q4_K_M.GGUF` |
| `snowflake-arctic-embed-m` | [ChristianAzinn/snowflake-arctic-embed-m-gguf](https://huggingface.co/ChristianAzinn/snowflake-arctic-embed-m-gguf) | `snowflake-arctic-embed-m--Q4_K_M.GGUF` |
| `snowflake-arctic-embed-s` | [ChristianAzinn/snowflake-arctic-embed-s-gguf](https://huggingface.co/ChristianAzinn/snowflake-arctic-embed-s-gguf) | `snowflake-arctic-embed-s--Q4_K_M.GGUF` |
| `snowflake-arctic-embed-xs` | [ChristianAzinn/snowflake-arctic-embed-xs-gguf](https://huggingface.co/ChristianAzinn/snowflake-arctic-embed-xs-gguf) | `snowflake-arctic-embed-xs--Q4_K_M.GGUF` |
| `nomic-embed-text-v1.5` | [nomic-ai/nomic-embed-text-v1.5-GGUF](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF) | `nomic-embed-text-v1.5.Q4_K_M.gguf` |
| `uae-large-v1` | [ChristianAzinn/uae-large-v1-gguf](https://huggingface.co/ChristianAzinn/uae-large-v1-gguf) | `uae-large-v1.Q4_K_M.gguf` |
| `labse` | [ChristianAzinn/labse-gguf](https://huggingface.co/ChristianAzinn/labse-gguf) | `labse.Q4_K_M.gguf` |
| `bge-large-en-v1.5` | [ChristianAzinn/bge-large-en-v1.5-gguf](https://huggingface.co/ChristianAzinn/bge-large-en-v1.5-gguf) | `bge-large-en-v1.5.Q4_K_M.gguf` |
| `bge-base-en-v1.5` | [ChristianAzinn/bge-base-en-v1.5-gguf](https://huggingface.co/ChristianAzinn/bge-base-en-v1.5-gguf) | `bge-base-en-v1.5.Q4_K_M.gguf` |
| `bge-small-en-v1.5` | [ChristianAzinn/bge-small-en-v1.5-gguf](https://huggingface.co/ChristianAzinn/bge-small-en-v1.5-gguf) | `bge-small-en-v1.5.Q4_K_M.gguf` |
| `gist-large-embedding-v0` | [ChristianAzinn/gist-large-embedding-v0-gguf](https://huggingface.co/ChristianAzinn/gist-large-embedding-v0-gguf) | `gist-large-embedding-v0.Q4_K_M.gguf` |
| `gist-embedding-v0` | [ChristianAzinn/gist-embedding-v0-gguf](https://huggingface.co/ChristianAzinn/gist-embedding-v0-gguf) | `gist-embedding-v0.Q4_K_M.gguf` |
| `gist-small-embedding-v0` | [ChristianAzinn/gist-small-embedding-v0-gguf](https://huggingface.co/ChristianAzinn/gist-small-embedding-v0-gguf) | `gist-small-embedding-v0.Q4_K_M.gguf` |
| `mxbai-embed-large-v1` | [ChristianAzinn/mxbai-embed-large-v1-gguf](https://huggingface.co/ChristianAzinn/mxbai-embed-large-v1-gguf) | `mxbai-embed-large-v1.Q4_K_M.gguf` |
| `acge_text_embedding` | [ChristianAzinn/acge_text_embedding-gguf](https://huggingface.co/ChristianAzinn/acge_text_embedding-gguf) | `acge_text_embedding-Q4_K_M.GGUF` |
| `gte-Qwen2-1.5B-instruct` | [second-state/gte-Qwen2-1.5B-instruct-GGUF](https://huggingface.co/second-state/gte-Qwen2-1.5B-instruct-GGUF) | `gte-Qwen2-1.5B-instruct-Q4_K_M.gguf` |
| `gte-Qwen2-7B-instruct` | [niancheng/gte-Qwen2-7B-instruct-Q4_K_M-GGUF](https://huggingface.co/niancheng/gte-Qwen2-7B-instruct-Q4_K_M-GGUF) | `gte-qwen2-7b-instruct-q4_k_m.gguf` |

## Models that the repository uses

The other engines accept a GGUF model that `llama-cpp-python` can run as a chat model.

<!-- table: used-models -->
| `model` | `remote_filename` | Used by |
|---|---|---|
| `TheBloke/TowerInstruct-7B-v0.1-GGUF` | `*Q4_K_M.gguf` | `ovos_gguf_plugin/translate.py` |
| `TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF` | `*Q4_K_M.gguf` | `examples/chat_example.py` |
| `Qwen/Qwen2-0.5B-Instruct-GGUF` | `*q8_0.gguf` | `examples/summarize_example.py` |
| `Qwen/Qwen2-0.5B-Instruct-GGUF` | `*q8_0.gguf` | `examples/lang_detect_example.py` |
| `afrideva/Smol-Llama-101M-Chat-v1-GGUF` | `*q2_k.gguf` | `test/test_e2e.py` |

The model `afrideva/Smol-Llama-101M-Chat-v1-GGUF` is a tiny model for the tests.

---
[← Prev](python.md) · [Home](index.md) · [Next →](localization.md)
