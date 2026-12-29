# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path

import pytest

from maskrt import __main__ as cli
from maskrt import guard as guard_mod
from maskrt import ner


@dataclass(frozen=True)
class _FakeEnt:
    start_char: int
    end_char: int
    label_: str


@dataclass(frozen=True)
class _FakeDoc:
    ents: list[_FakeEnt]


class _FakeNlp:
    def __init__(self, hits: list[tuple[str, str]]) -> None:
        self._hits = hits

    def __call__(self, text: str) -> _FakeDoc:
        ents: list[_FakeEnt] = []
        for phrase, label in self._hits:
            start = text.find(phrase)
            if start >= 0:
                ents.append(_FakeEnt(start, start + len(phrase), label))
        return _FakeDoc(ents)


def test_guard_stops_structured_pii_leaks_across_german_and_english() -> None:
    g = guard_mod.MaskingGuard(mode="rules")
    assert g.mode == "rules"
    assert g.language == "both"
    assert g.active_detectors == ("rules",)

    samples = [
        (
            "Contact user.person@example.com or ops@internal.example",
            ["user.person@example.com", "ops@internal.example"],
        ),
        (
            "Wire IBAN DE89 3704 0044 0532 0130 00 and DE02120300000000202051",
            ["DE89 3704 0044 0532 0130 00", "DE02120300000000202051"],
        ),
        (
            "Reach +1 (555) 010-0200, 555-010-0999, or +44 20 7946 0958",
            ["+1 (555) 010-0200", "555-010-0999", "+44 20 7946 0958"],
        ),
        (
            "Kundennummer KD-2093-118, geb. 17.06.1989, Quittenweg 7, 34121 Kassel",
            ["KD-2093-118", "17.06.1989", "Quittenweg 7, 34121 Kassel"],
        ),
        ("Herr Bauer and Isla McKenzie (DOB 1999-04-12)", ["Bauer", "Isla McKenzie", "1999-04-12"]),
    ]
    for raw, secrets in samples:
        redacted = g.redact(raw)
        for secret in secrets:
            assert secret not in redacted, (raw, secret, redacted)


def test_guard_preserves_benign_technical_lookalikes() -> None:
    g = guard_mod.MaskingGuard(mode="rules")
    benign_cases = [
        ("git commit a1b2c3d4e5f6789012345678901234567890abcd merged", "a1b2c3d4e5f6789012345678901234567890abcd"),
        ("version 1.2.3.4 and semver 10.20.30.40 and v4.10.255.254", "10.20.30.40"),
        ("request id 550e8400-e29b-41d4-a716-446655440000", "550e8400-e29b-41d4-a716-446655440000"),
        ("nil uuid 00000000-0000-0000-0000-000000000000 allowed", "00000000-0000-0000-0000-000000000000"),
        ("fake number 000-000-0000 used in examples", "000-000-0000"),
        ("timestamp 2026-01-15T10:30:00Z and epoch 1766889600", "2026-01-15T10:30:00Z"),
        ("hex color #A1B2C3D4 and short hash abcd1234", "#A1B2C3D4"),
        ("Start am 01.12.2026 in Raum 2.14", "01.12.2026"),
    ]
    for raw, expected in benign_cases:
        assert expected in g.redact(raw), (raw, expected)


def test_guard_ner_stops_name_leaks_and_drops_digit_lookalikes() -> None:
    fake_nlp = _FakeNlp(
        [
            ("Martin Koch", "PERSON"),
            ("semver 10.20.30.40 build", "PERSON"),
            ("A1B2C3D4", "PERSON"),
            ("Berlin", "LOC"),
        ]
    )
    g = guard_mod.MaskingGuard(ner_pipelines={"fake_en": fake_nlp})
    assert g.active_detectors == ("rules", "fake_en")

    pii_text = "Please notify Martin Koch in Berlin via martin@firma.example."
    res = g.protect(pii_text)
    assert "Martin Koch" not in res.masked
    assert "Berlin" not in res.masked
    assert "martin@firma.example" not in res.masked
    assert res.mapping["[PERSON_1]"] == "Martin Koch"
    assert res.mapping["[EMAIL_1]"] == "martin@firma.example"

    assert g.restore("Confirmed for [PERSON_1] ([EMAIL_1]).", res.mapping, robust=False) == (
        "Confirmed for Martin Koch (martin@firma.example)."
    )
    assert g.restore("Confirmed for [Person 1] and [PERSON_99].", res.mapping, robust=True) == (
        "Confirmed for Martin Koch and [PERSON_99]."
    )

    lookalike_text = "semver 10.20.30.40 build and hex #A1B2C3D4"
    out = g.redact(lookalike_text)
    assert "10.20.30.40" in out
    assert "#A1B2C3D4" in out


def test_guard_iban_checksum_option() -> None:
    strict_guard = guard_mod.MaskingGuard(mode="rules", require_iban_checksum=True)
    assert "DE91 9999 0001 0648 4898 90" in strict_guard.redact("Invalid IBAN DE91 9999 0001 0648 4898 90")
    assert "DE54 9999 0001 0648 4898 90" not in strict_guard.redact("Valid IBAN DE54 9999 0001 0648 4898 90")


def test_guard_auto_falls_back_to_rules_when_spacy_models_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(guard_mod, "load_optional", lambda _name: None)
    g = guard_mod.MaskingGuard(mode="auto", language="en")
    assert g.active_detectors == ("rules",)
    assert "alice@corp.example" not in g.redact("Mail alice@corp.example")


def test_guard_auto_uses_multilingual_fallback_when_lang_models_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_multi = _FakeNlp([("Jana Kowalczyk", "PER")])

    def fake_optional(name: str) -> _FakeNlp | None:
        return fake_multi if name == ner.SPACY_MODELS["multi"] else None

    monkeypatch.setattr(guard_mod, "load_optional", fake_optional)
    g = guard_mod.MaskingGuard(mode="auto", language="de")
    assert g.active_detectors == ("rules", ner.SPACY_MODELS["multi"])
    assert "Jana Kowalczyk" not in g.redact("Hallo Jana Kowalczyk")


def test_missing_spacy_model_reports_download_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(ner, "MODELS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match=r"python -m spacy download nonexistent_spacy_model_xyz"):
        ner.load_model("nonexistent_spacy_model_xyz")
    assert ner.load_optional("nonexistent_spacy_model_xyz") is None


def test_module_redact_and_standalone_drawerrr_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MASKRT_GUARD_MODE", "rules")
    guard_mod._DEFAULT_GUARDS.clear()

    out = guard_mod.redact("Call +1 (555) 010-0200 or mail alice@corp.example")
    assert "(555) 010-0200" not in out
    assert "alice@corp.example" not in out

    adapter_path = Path(__file__).resolve().parent.parent / "drawerrr_adapter.py"
    spec = importlib.util.spec_from_file_location("drawerrr_adapter_test", adapter_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    adapter_out: str = mod.redact("Wire DE89 3704 0044 0532 0130 00")
    assert "DE89 3704 0044 0532 0130 00" not in adapter_out


def test_cli_guard_command(capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["guard", "--mode", "rules", "Mail alice@corp.example, call 555-010-0999"])
    captured = capsys.readouterr().out
    assert "alice@corp.example" not in captured
    assert "555-010-0999" not in captured
    assert "[EMAIL_1]" in captured and "[PHONE_1]" in captured
