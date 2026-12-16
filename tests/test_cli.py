"""Linha de comando (`python -m brgliner`), no modo só-regex: sem modelo nem GPU."""

from __future__ import annotations

import io
import json
import subprocess
import sys

from brgliner.__main__ import main

TEXT = "Meu CPF é 529.982.247-25 e a placa ABC1D23."


def test_tag_from_argument(capsys):
    assert main([TEXT]) == 0
    out, err = capsys.readouterr()
    assert out.strip() == "Meu CPF é [CPF] e a placa [PLACA]."
    assert "só regex" in err


def test_mask_from_stdin(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO(TEXT))
    main(["--strategy", "mask"])
    assert capsys.readouterr().out.strip() == "Meu CPF é ***.982.247-** e a placa *******."


def test_fake_with_seed_is_reproducible(capsys):
    main(["--strategy", "fake", "--seed", "3", TEXT])
    first = capsys.readouterr().out
    main(["--strategy", "fake", "--seed", "3", TEXT])
    assert capsys.readouterr().out == first
    assert "529.982.247-25" not in first


def test_json_output(capsys):
    main(["--json", TEXT])
    payload = json.loads(capsys.readouterr().out)
    assert payload["text"] == "Meu CPF é [CPF] e a placa [PLACA]."
    assert [s["label"] for s in payload["spans"]] == ["cpf", "placa"]
    assert payload["spans"][0]["checksum_valid"] is True


def test_runs_as_module():
    result = subprocess.run(
        [sys.executable, "-m", "brgliner", TEXT], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "Meu CPF é [CPF] e a placa [PLACA]."
