# AGENTS.md

`ovos-gguf-plugin` runs local GGUF models with `llama-cpp-python` as OpenVoiceOS plugins: chat, summarizer, translator, language detector, dialog transformer and text embedder.

## Map

| Path | Content |
|---|---|
| `ovos_gguf_plugin/chat.py` | `GGUFChatEngine`, model load, message rules, end marker removal, sentence stream |
| `ovos_gguf_plugin/summarizer.py` | `GGUFSummarizer` |
| `ovos_gguf_plugin/translate.py` | `GGUFTextTranslator`, `GGUFTextLangDetector` |
| `ovos_gguf_plugin/dialog_transformers.py` | `GGUFDialogTransformer` |
| `ovos_gguf_plugin/embeddings.py` | `GGUFEmbeddings`, `DEFAULT_MODELS` |
| `ovos_gguf_plugin/prompts.py` | prompt load from `ovos_gguf_plugin/locale/` |
| `ovos_gguf_plugin/version.py` | written by the release workflows, do not edit |
| `examples/` | one script for each task except the dialog transformer |
| `test/` | unit tests, and end-to-end tests that download small models |
| `docs/` | user documentation, start at `docs/index.md` |

## Setup and tests

```bash
uv venv
uv pip install --python .venv/bin/python --prerelease=allow -e ".[test]"
.venv/bin/python -m pytest test/
ruff check .
python3 docs/check_examples.py
```

- `.github/workflows/build_tests.yml` installs the `test` extra and runs `test/`.
- `.github/workflows/coverage.yml` runs the same tests with coverage.
- `.github/workflows/lint.yml` runs `ruff check`.
- `test/test_e2e.py` and `test/test_e2e_persona_pipeline.py` download real models. Run the other files for a quick check.
- No workflow runs `docs/check_examples.py`. Run it after a change to a key, a default, a class, a prompt file or a model name.

## Rules that a test or a workflow enforces

- If the package imports `linguatag` or `langcodes`, `pyproject.toml` must declare it (`test/test_requirements.py`).
- The default name of `GGUFDialogTransformer` is its entry point name (`test/test_transformer_names.py`).
- All eight prompt files exist in `locale/en-us/` (`test/test_prompts.py`).
- `stream_tokens` removes the end markers, also a marker that arrives in parts (`test/test_end_markers.py`).
- `stream_sentences` never gives an empty answer for a reply with text (`test/test_stream_sentences_never_silent.py`).
- `continue_chat` accepts a `tools` argument (`test/test_continue_chat_tools_kwarg.py`).
- The translation prompt holds language names, not tags (`test/test_translate_prompt.py`).
- `locale-check.yml`, `license_check.yml`, `pip_audit.yml`, `opm-check.yml` and `repo-health.yml` run on a pull request to `dev`.
