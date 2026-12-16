"""Propagação: o que foi achado uma vez é marcado nas outras aparições."""

from __future__ import annotations

from brgliner.propagate import propagate, trim_names
from brgliner.spans import Span


def span(text: str, piece: str, label: str, score: float = 0.9, nth: int = 0) -> Span:
    start = -1
    for _ in range(nth + 1):
        start = text.index(piece, start + 1)
    return Span(start, start + len(piece), label, piece, score)


def found(text: str, spans: list[Span]) -> list[tuple[str, str]]:
    return [(s.label, s.text) for s in propagate(text, spans)]


def test_first_name_alone_is_marked():
    text = "Eu, Carla Mendes Rocha, declaro. Carla assina."
    assert found(text, [span(text, "Carla Mendes Rocha", "person")]) == [
        ("person", "Carla Mendes Rocha"),
        ("person", "Carla"),
    ]


def test_neighbor_parts_become_one_span():
    text = "Carla Mendes Rocha requer. Depois, Carla Rocha e a Sra. Mendes da Rocha assinam."
    assert found(text, [span(text, "Carla Mendes Rocha", "person")]) == [
        ("person", "Carla Mendes Rocha"),
        ("person", "Carla Rocha"),
        ("person", "Mendes da Rocha"),
    ]


def test_surname_alone_needs_a_treatment():
    text = "Carla Mendes Rocha requer. A Rocha concorda; o Sr. Rocha também. Rocha Ltda. recusa."
    out = propagate(text, [span(text, "Carla Mendes Rocha", "person")])
    assert [(s.text, text[s.start - 4 : s.start]) for s in out[1:]] == [("Rocha", "Sr. ")]


def test_name_followed_by_company_suffix_is_not_a_person():
    text = "Ana Teixeira assina. Contratada: Ana Teixeira S/A."
    out = found(text, [span(text, "Ana Teixeira", "person")])
    assert out == [("person", "Ana Teixeira")]


def test_part_next_to_marked_name_is_not_swallowed():
    text = "Carla Mendes Rocha e Carla"
    assert found(text, [span(text, "Carla Mendes Rocha", "person")]) == [
        ("person", "Carla Mendes Rocha"),
        ("person", "Carla"),
    ]


def test_exact_repeats_of_any_label():
    text = "CPF 529.982.247-25 confere. Repito: 529.982.247-25."
    first = Span(4, 18, "cpf", "529.982.247-25", 1.0, True)
    out = propagate(text, [first])
    assert [(s.label, s.start) for s in out] == [("cpf", 4), ("cpf", 36)]
    assert out[1].checksum_valid is True


def test_false_positive_guards():
    text = (
        "Paulo Rocha da Silva mora em São Paulo, perto da rocha grande. Rua Mendes, 10. Ana e Ana."
    )
    spans = [
        span(text, "Paulo Rocha da Silva", "person"),
        span(text, "Rua Mendes, 10", "address"),
        span(text, "Ana", "person"),
    ]
    out = found(text, spans)
    assert ("person", "Paulo") not in out  # "São Paulo" é cidade
    assert ("person", "rocha") not in out  # minúscula: é pedra
    assert ("address", "Rua Mendes, 10") in out  # já marcado: não vira pessoa
    assert out.count(("person", "Ana")) == 2  # 3 letras propaga como parte do nome


def test_all_caps_name():
    text = "Carla Rocha. ASSINATURA: CARLA ROCHA"
    assert found(text, [span(text, "Carla Rocha", "person")])[-1] == ("person", "CARLA ROCHA")


def test_no_partial_words_and_no_overlaps():
    text = "Carlos e Carla. Carlinha não é Carla? Carla."
    out = propagate(text, [span(text, "Carla", "person")])
    assert [s.text for s in out] == ["Carla", "Carla", "Carla"]
    assert not any(a.overlaps(b) for a, b in zip(out, out[1:], strict=False))


def test_trim_names_drops_trailing_lowercase_words():
    text = "Maria confirma. Mendes da Rocha assina. aqui é a carla rocha"
    spans = [
        span(text, "Maria confirma", "person"),
        span(text, "Mendes da Rocha assina", "person"),
        span(text, "carla rocha", "person"),
        span(text, "aqui", "address"),  # só nomes são ajustados
    ]
    assert [s.text for s in trim_names(spans)] == [
        "Maria",
        "Mendes da Rocha",
        "carla rocha",
        "aqui",
    ]
