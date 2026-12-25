# Prompts and languages
<!-- agent-hint
covers: the prompt files, their slots, the language that selects them, how to add a language
source: ovos_gguf_plugin/prompts.py, ovos_gguf_plugin/locale/en-us/, ovos_gguf_plugin/summarizer.py, ovos_gguf_plugin/translate.py
generated: no
verify: python3 docs/check_examples.py
see: configuration.md
-->

This page says where the prompt text of the plugin comes from, and how to translate it.

## Prompt files

The package keeps its prompts in `ovos_gguf_plugin/locale/<lang>/`. [ovos-spec-tools](https://github.com/OpenVoiceOS/ovos-spec-tools) loads them. The chat engine has no prompt file.

<!-- table: prompts -->
| File | Engine | Slots |
|---|---|---|
| `summarize_system.prompt` | Summarizer | none |
| `summarize_user.prompt` | Summarizer | `{{content}}` |
| `translate_system.prompt` | Translator | none |
| `translate_no_source.prompt` | Translator | `{{target}}`, `{{text}}` |
| `translate_with_source.prompt` | Translator | `{{source}}`, `{{target}}`, `{{text}}` |
| `detect_system.prompt` | Language detector | none |
| `detect_user.prompt` | Language detector | `{{text}}` |
| `dialog_transform_system.prompt` | Dialog transformer | none |

A slot has two braces on each side. A single brace is normal text, and the plugin fills no slot inside a fenced code block.

## Which language applies

The `lang` of the OVOS configuration selects the prompt files, also for the translator. The target language of a translation does not change the prompt language. The `lang` argument of `summarize` selects the user prompt of the summarizer.

The engines read the system prompt when they load. A `system_prompt` key in the config replaces the file.

## Languages

The package has prompt files in `en-us` only. pt-PT, pt-BR, es-CO, fr-FR, it-IT, de-DE, nl-NL, da-DK, kab, hi-IN, bn-IN and mwr have no prompt files. These languages and all others use the English prompts.

The languages that an engine can translate or detect depend on the model. The plugin declares no language list.

## Add a language

1. In the plugin source, make the folder `ovos_gguf_plugin/locale/<lang>/`, for example `pt-pt/`.
2. Copy the files from `en-us/` with the same names.
3. Translate the text. Keep each slot as it is.
4. Install the plugin from that source, then restart OpenVoiceOS.

When a language has no folder, the plugin uses the folder of the nearest language. For example, with a `pt-pt/` folder and no `pt-br/` folder, pt-BR uses the `pt-pt/` files. When no near language has a folder, or a file is missing from the folder, the plugin uses the `en-us` file.

---
[← Prev](models.md) · [Home](index.md)
