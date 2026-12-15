"""Montagem do dataset de treino: junta as fontes, filtra, equilibra e divide em treino/validação.

Fontes e proporções (README, "Composição da v1"):

| Fonte              | Parte | O que é                                                     |
|--------------------|-------|-------------------------------------------------------------|
| `llm`              | 42%   | texto do gemma3:4b com placeholders                         |
| `llm_negativo`     | 8%    | texto do LLM sem dado pessoal, cheio de números (negativos) |
| `template`         | 28%   | qualificação, formulário e frases escritas à mão           |
| `template_negativo`| 7%    | formulários e frases sem dado pessoal                       |
| `lener`            | 15%   | LeNER-Br pseudonimizado (~1/4 sem pessoa = negativo)        |

Cada tentativa nº i de cada fonte usa uma seed derivada de (seed, fonte, i) e é gravada em
`<out>/cache/<fonte>.jsonl`, aprovada ou não. Se a geração for interrompida, rodar de novo continua
de onde parou, e os exemplos já feitos não mudam.
"""

from __future__ import annotations

import json
import math
import random
import re
import time
import zlib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from brgliner.labels import BR_IDS, MODEL_LABELS
from brgliner_data import llm, templates
from brgliner_data.corpora import lener
from brgliner_data.generators import ValueGenerator
from brgliner_data.negatives import DATE_YEARS, MONTHS
from brgliner_data.placeholders import Filled, TemplateError, fill
from brgliner_data.quality import template_problems
from brgliner_data.records import alignment_problems, to_record

SHARES: dict[str, float] = {
    "template": 0.28,
    "template_negativo": 0.07,
    "lener": 0.15,
    "llm_negativo": 0.08,
    "llm": 0.42,
}
"""Ordem de execução: as fontes rápidas primeiro, para um erro aparecer logo, e o LLM por último."""

LLM_SOURCES = ("llm", "llm_negativo")

# "20/05/1948", "20.05.1948" ou "20 de maio de 1948": dia, mês e ano em grupos nomeados.
_DATE = re.compile(
    r"\b(?P<d1>\d{1,2})([/.])(?P<m1>\d{1,2})\2(?P<y1>\d{4})\b"
    rf"|\b(?P<d2>\d{{1,2}}) de (?P<m2>{'|'.join(MONTHS)}) de (?P<y2>\d{{4}})\b",
    re.IGNORECASE,
)
SPREAD_SHARE = 0.5
"""Fração das datas fora de entidade que ganham um ano novo na montagem."""


def spread_date_years(record: dict, rng: random.Random) -> tuple[dict, int]:
    """Sorteia de novo o ano de parte das datas que NÃO são entidade (vistoria, contrato…).

    O texto do LLM fica no cache já preenchido, e nele as datas quaisquer são quase todas recentes
    (o gemma escreve "2023"), enquanto as de nascimento são antigas. Trocar só o ano (4 dígitos por
    4 dígitos) desfaz o atalho "ano antigo = nascimento" sem rodar o LLM de novo: as posições dos
    spans não mudam. Devolve o registro novo e quantas datas mudaram.
    """
    text = record["input"]
    spans = [(e["start"], e["end"]) for ents in record["output"]["entities"].values() for e in ents]
    changed = 0
    for m in _DATE.finditer(text):
        if any(start < m.end() and m.start() < end for start, end in spans):
            continue
        if rng.random() >= SPREAD_SHARE:
            continue
        year = "y1" if m.group("y1") else "y2"
        day = int(m.group("d1") or m.group("d2"))
        month = m.group("m1") or m.group("m2")
        if day == 29 and month.lower() in ("2", "02", "fevereiro"):
            continue  # 29 de fevereiro só existe em ano bissexto
        start, end = m.span(year)
        text = text[:start] + str(rng.randint(*DATE_YEARS)) + text[end:]
        changed += 1
    return {**record, "input": text}, changed


NEEDS_NAME_FILTER = ("llm", "llm_negativo", "lener")


@dataclass
class Attempt:
    i: int
    ok: bool
    reason: str = ""
    family: str = ""
    record: dict | None = None
    corrupted: int = 0
    seconds: float = 0.0


@dataclass
class Config:
    out: Path = Path("data/synthetic")
    train: int = 6000
    val: int = 600
    seed: int = 0
    model: str = "gemma3:4b"
    name_threshold: float = 0.3
    sources: tuple[str, ...] = tuple(SHARES)
    targets: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        total = self.train + self.val
        self.targets = {source: math.ceil(SHARES[source] * total) for source in SHARES}


class Builder:
    def __init__(self, config: Config, log: Callable[[str], None] = print) -> None:
        self.config = config
        self.log = log
        self.generator = ValueGenerator(seed=config.seed)
        self.label_counts: Counter[str] = Counter()  # exemplos aceitos que contêm cada rótulo
        self._name_filter = None
        self._lener: tuple[list[templates.Template], list[templates.Template]] | None = None

    # --- Infra ---------------------------------------------------------------------------------

    def _seed(self, source: str, i: int) -> int:
        return zlib.crc32(f"{self.config.seed}:{source}:{i}".encode())

    def _cache(self, source: str) -> Path:
        return self.config.out / "cache" / f"{source}.jsonl"

    def _load(self, source: str) -> list[Attempt]:
        path = self._cache(source)
        if not path.exists():
            return []
        return [Attempt(**json.loads(line)) for line in path.read_text().splitlines() if line]

    @property
    def name_filter(self):
        if self._name_filter is None:
            from brgliner_data.name_filter import NameLeakFilter

            self.log("carregando o modelo base para o filtro de nomes…")
            self._name_filter = NameLeakFilter(threshold=self.config.name_threshold)
        return self._name_filter

    def _finish(self, i: int, family: str, filled: Filled, source: str) -> Attempt:
        """Checagens comuns a todas as fontes depois do preenchimento."""
        model_spans = [s for s in filled.spans if s.label in MODEL_LABELS]
        if problems := alignment_problems(filled.text, model_spans):
            return Attempt(i, False, "alinhamento: " + problems[0], family)
        if source.endswith("negativo") and model_spans:
            return Attempt(i, False, "negativo com entidade", family)
        if source in NEEDS_NAME_FILTER and (
            leaks := self.name_filter.leaks([filled.text], [filled.spans])[0]
        ):
            return Attempt(i, False, "nome vazado: " + ", ".join(leaks), family)
        record = to_record(filled.text, filled.spans)
        return Attempt(i, True, "", family, record, len(filled.corrupted))

    # --- Fontes --------------------------------------------------------------------------------

    def _template(self, i: int, negative: bool) -> Attempt:
        source = "template_negativo" if negative else "template"
        seed = self._seed(source, i)
        rng = random.Random(seed)
        self.generator.reseed(seed)
        t = templates.negative_template(rng) if negative else templates.positive_template(rng)
        return self._finish(i, t.family, fill(t.text, self.generator, genders=t.genders), source)

    def _lener_item(self, i: int) -> Attempt:
        if self._lener is None:
            items = list(lener.templates(random.Random(self.config.seed)))
            people = [t for t in items if t.family == "lener"]
            negatives = [t for t in items if t.family != "lener"]
            self._lener = (people, negatives)
            self.log(f"LeNER-Br: {len(people)} frases com pessoa, {len(negatives)} sem")
        people, negatives = self._lener
        k, r = divmod(i, 4)  # a cada 4: 3 com pessoa, 1 negativa
        t = negatives[k % len(negatives)] if r == 3 else people[(3 * k + r) % len(people)]
        self.generator.reseed(self._seed("lener", i))
        return self._finish(i, t.family, fill(t.text, self.generator, genders=t.genders), "lener")

    def _pick_labels(self, genre: llm.Genre, rng: random.Random) -> list[str]:
        """Sorteia de 2 a 5 rótulos do gênero, favorecendo os que apareceram menos até agora."""
        pool = list(genre.labels)
        chosen: list[str] = []
        for _ in range(min(len(pool), rng.randint(2, 5))):
            weights = [1 / math.sqrt(1 + self.label_counts[label]) for label in pool]
            label = rng.choices(pool, weights=weights)[0]
            chosen.append(label)
            pool.remove(label)
        if "person" in genre.labels and "person" not in chosen and rng.random() < 0.8:
            chosen[0] = "person"
        return chosen

    def _llm(self, i: int, negative: bool) -> Attempt:
        source = "llm_negativo" if negative else "llm"
        seed = self._seed(source, i)
        rng = random.Random(seed)
        if negative:
            genre = rng.choice(llm.NEGATIVE_GENRES)
            prompt, _ = llm.build_negative_prompt(genre, rng)
        else:
            genre = rng.choice(llm.GENRES)
            prompt, _ = llm.build_prompt(genre, rng, self._pick_labels(genre, rng))
        output = self._generate(prompt, seed)
        self.generator.reseed(seed)
        text = llm.fill_non_sensitive(output.text, self.generator)
        if problems := template_problems(text, self.generator):
            return Attempt(i, False, problems[0], genre.name, seconds=output.seconds)
        self.generator.reseed(seed)
        try:
            filled = fill(text, self.generator)
        except TemplateError as error:  # pragma: no cover (template_problems já pegou)
            return Attempt(i, False, str(error), genre.name, seconds=output.seconds)
        attempt = self._finish(i, genre.name, filled, source)
        attempt.seconds = output.seconds
        return attempt

    def _produce(self, source: str, i: int) -> Attempt:
        # Um template com defeito reprova só aquela tentativa, em vez de derrubar a geração.
        try:
            if source in ("template", "template_negativo"):
                return self._template(i, negative=source == "template_negativo")
            if source == "lener":
                return self._lener_item(i)
            return self._llm(i, negative=source == "llm_negativo")
        except TemplateError as error:
            return Attempt(i, False, f"erro de template: {error}")

    def _generate(self, prompt: str, seed: int) -> llm.LLMOutput:
        """Chama o Ollama; se ele cair, espera e tenta de novo (até ~10 min) antes de desistir."""
        for wait in (5, 15, 30, 60, 120, 180, 240):
            try:
                return llm.generate(self.config.model, prompt, seed=seed)
            except Exception as error:  # conexão recusada, timeout, erro 500 do Ollama…
                self.log(f"Ollama falhou ({error}); tentando de novo em {wait} s")
                time.sleep(wait)
        return llm.generate(self.config.model, prompt, seed=seed)

    # --- Execução ------------------------------------------------------------------------------

    def _count(self, attempt: Attempt) -> None:
        if attempt.ok and attempt.record:
            for label, spans in attempt.record["output"]["entities"].items():
                if spans:
                    self.label_counts[label] += 1

    def cached(self, source: str) -> bool:
        """A fonte já tem no cache todos os exemplos aceitos de que precisa?"""
        return sum(a.ok for a in self._load(source)) >= self.config.targets[source]

    def run_source(self, source: str) -> list[Attempt]:
        target = self.config.targets[source]
        attempts = self._load(source)
        for attempt in attempts:
            self._count(attempt)
        accepted = sum(a.ok for a in attempts)
        if accepted >= target:
            self.log(f"[{source}] já completo no cache: {accepted}/{target}")
            return attempts
        if attempts:
            self.log(
                f"[{source}] retomando: {accepted}/{target} aceitos em {len(attempts)} tentativas"
            )

        path = self._cache(source)
        path.parent.mkdir(parents=True, exist_ok=True)
        start, start_accepted = time.perf_counter(), accepted
        with path.open("a", encoding="utf-8") as cache:
            i = attempts[-1].i + 1 if attempts else 0
            while accepted < target:
                attempt = self._produce(source, i)
                cache.write(json.dumps(attempt.__dict__, ensure_ascii=False) + "\n")
                cache.flush()
                attempts.append(attempt)
                self._count(attempt)
                accepted += attempt.ok
                i += 1
                if source in LLM_SOURCES and (i % 25 == 0 or accepted == target):
                    done = accepted - start_accepted
                    elapsed = time.perf_counter() - start
                    eta = elapsed / done * (target - accepted) / 60 if done else float("nan")
                    rate = accepted / len(attempts)
                    self.log(f"[{source}] {accepted}/{target} aceitos ({rate:.0%}), "
                             f"faltam ~{eta:.0f} min")  # fmt: skip
        self.log(f"[{source}] pronto: {accepted}/{target} aceitos em {len(attempts)} tentativas")
        return attempts

    def run(self) -> dict:
        all_attempts = {source: self.run_source(source) for source in self.config.sources}
        return self.assemble(all_attempts)

    def assemble(self, all_attempts: dict[str, list[Attempt]]) -> dict:
        """Junta os aceitos, embaralha, divide treino/validação e grava arquivos + estatísticas."""
        examples: list[tuple[str, Attempt]] = []
        for source, attempts in all_attempts.items():
            accepted = [a for a in attempts if a.ok][: self.config.targets[source]]
            examples += [(source, a) for a in accepted]
        respread = 0
        for k, (source, attempt) in enumerate(examples):
            rng = random.Random(self._seed(f"datas:{source}", attempt.i))
            record, changed = spread_date_years(attempt.record, rng)
            examples[k] = (source, replace(attempt, record=record))
            respread += changed
        random.Random(self.config.seed).shuffle(examples)
        n_val = min(self.config.val, len(examples) // 10)
        splits = {"val": examples[:n_val], "train": examples[n_val:]}

        out = self.config.out
        for split, rows in splits.items():
            with (out / f"{split}.jsonl").open("w", encoding="utf-8") as f:
                for _, attempt in rows:
                    f.write(json.dumps(attempt.record, ensure_ascii=False) + "\n")

        stats = self._stats(all_attempts, splits)
        stats["datas_com_ano_novo"] = respread
        (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
        return stats

    @staticmethod
    def _stats(all_attempts: dict[str, list[Attempt]], splits: dict) -> dict:
        rows = [a for rows in splits.values() for _, a in rows]
        mentions: Counter[str] = Counter()
        with_label: Counter[str] = Counter()
        for a in rows:
            for label, spans in a.record["output"]["entities"].items():
                mentions[label] += len(spans)
                with_label[label] += bool(spans)
        negatives = sum(not any(a.record["output"]["entities"].values()) for a in rows)
        total_ids = sum(v for label, v in mentions.items() if label in BR_IDS)
        reasons = {
            source: Counter(a.reason.split(":")[0] for a in attempts if not a.ok).most_common()
            for source, attempts in all_attempts.items()
        }
        return {
            "exemplos": {split: len(r) for split, r in splits.items()},
            "por_fonte": Counter(source for r in splits.values() for source, _ in r),
            "negativos": f"{negatives} ({negatives / max(len(rows), 1):.0%})",
            "ids_corrompidos": f"{sum(a.corrupted for a in rows)} de {total_ids} menções de ID",
            "exemplos_com_rotulo": dict(with_label.most_common()),
            "mencoes_por_rotulo": dict(mentions.most_common()),
            "tentativas": {s: len(a) for s, a in all_attempts.items()},
            "motivos_de_descarte": reasons,
        }
