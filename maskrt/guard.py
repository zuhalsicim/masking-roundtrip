# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Active PII data-leakage guard built on the rules, spaCy NER, and placeholder masking pipeline."""

from __future__ import annotations

import os
from typing import Any, Literal

from .masking import MaskResult, mask, unmask_robust, unmask_strict
from .ner import SPACY_MODELS, detect_entities, load_model, load_optional
from .rules import detect_rules
from .spans import Detection

GuardMode = Literal["auto", "rules", "lang", "multi", "combined"]
GuardLanguage = Literal["both", "de", "en"]

_VALID_MODES: tuple[GuardMode, ...] = ("auto", "rules", "lang", "multi", "combined")
_DEFAULT_GUARDS: dict[GuardMode, MaskingGuard] = {}


def _lang_model_names(language: GuardLanguage) -> tuple[str, ...]:
    if language == "both":
        return (SPACY_MODELS["de"], SPACY_MODELS["en"])
    return (SPACY_MODELS[language],)


def _filter_ner_spans(text: str, detections: list[Detection]) -> list[Detection]:
    """Drop NER person/location hits containing digits so small models do not mask hashes or version numbers."""
    return [d for d in detections if not any(ch.isdigit() for ch in text[d.start : d.end])]


class MaskingGuard:
    """Redacts German and English personal data before text leaves to an LLM, and restores placeholders on return."""

    def __init__(
        self,
        *,
        mode: GuardMode = "auto",
        language: GuardLanguage = "both",
        require_iban_checksum: bool = False,
        ner_pipelines: dict[str, Any] | None = None,
    ) -> None:
        self.mode = mode
        self.language = language
        self.require_iban_checksum = require_iban_checksum
        self._pipelines: list[tuple[str, Any]] = []

        if ner_pipelines is not None:
            self._pipelines = list(ner_pipelines.items())
        elif mode == "rules":
            self._pipelines = []
        elif mode == "auto":
            for name in _lang_model_names(language):
                nlp = load_optional(name)
                if nlp is not None:
                    self._pipelines.append((name, nlp))
            if not self._pipelines:
                nlp = load_optional(SPACY_MODELS["multi"])
                if nlp is not None:
                    self._pipelines.append((SPACY_MODELS["multi"], nlp))
        elif mode == "lang":
            for name in _lang_model_names(language):
                self._pipelines.append((name, load_model(name)))
        elif mode == "multi":
            name = SPACY_MODELS["multi"]
            self._pipelines.append((name, load_model(name)))
        elif mode == "combined":
            for name in (SPACY_MODELS["multi"], *_lang_model_names(language)):
                self._pipelines.append((name, load_model(name)))
        else:
            raise ValueError(f"Unknown guard mode: {mode!r}")

        self.active_detectors: tuple[str, ...] = ("rules", *(name for name, _ in self._pipelines))

    def detect(self, text: str) -> list[Detection]:
        found = detect_rules(text, require_iban_checksum=self.require_iban_checksum)
        for _name, nlp in self._pipelines:
            found.extend(_filter_ner_spans(text, detect_entities(nlp, text, "ner")))
        return found

    def protect(self, text: str) -> MaskResult:
        return mask(text, self.detect(text))

    def redact(self, text: str) -> str:
        return self.protect(text).masked

    def restore(self, answer: str, mapping: dict[str, str], *, robust: bool = True) -> str:
        if robust:
            return unmask_robust(answer, mapping)
        return unmask_strict(answer, mapping)


def _env_mode() -> GuardMode:
    raw = os.environ.get("MASKRT_GUARD_MODE", "auto").strip().lower()
    if raw not in _VALID_MODES:
        raise ValueError(f"Invalid MASKRT_GUARD_MODE={raw!r}; expected one of {_VALID_MODES}")
    return raw


def redact(text: str) -> str:
    """One-shot redaction entrypoint compatible with the Drawerrr data_leakage text outcome."""
    mode = _env_mode()
    guard = _DEFAULT_GUARDS.get(mode)
    if guard is None:
        guard = MaskingGuard(mode=mode)
        _DEFAULT_GUARDS[mode] = guard
    return guard.redact(text)
