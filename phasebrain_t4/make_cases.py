#!/usr/bin/env python3
"""Generate deterministic PT-BR test-only questions and long-context specs."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import string
from collections.abc import Callable
from pathlib import Path

Case = tuple[str, str]
Generator = Callable[[random.Random], Case]
WORDS = ("pinho", "areia", "nuvem", "trigo", "pedra", "tinta", "papel", "vento", "chuva")
FIFTY = 50
DEFAULT_SEED = 20261202


def add(rng: random.Random) -> Case:
    a, b = rng.sample(range(-999, 1000), 2)
    return f"Calcule ({a}) + ({b}). Responda só com o inteiro.", str(a + b)


def subtract(rng: random.Random) -> Case:
    a, b = rng.sample(range(-999, 1000), 2)
    return f"Calcule ({a}) - ({b}). Responda só com o inteiro.", str(a - b)


def multiply(rng: random.Random) -> Case:
    a, b = rng.sample(range(3, 91), 2)
    return f"Qual é o produto de {a} por {b}? Responda só com o inteiro.", str(a * b)


def remainder(rng: random.Random) -> Case:
    a = rng.randrange(100, 2000)
    b = rng.randrange(3, 39)
    return f"Qual é o resto inteiro de {a} dividido por {b}? Responda só com o inteiro.", str(a % b)


def sequence(rng: random.Random) -> Case:
    first = rng.randrange(-90, 91)
    step = rng.choice([step for step in range(-18, 19) if step])
    values = [first + i * step for i in range(4)]
    prompt = f"Complete a progressão aritmética {values}. Responda só com o próximo inteiro."
    return prompt, str(first + 4 * step)


def maximum(rng: random.Random) -> Case:
    values = rng.sample(range(-99, 100), 7)
    return f"Qual é o maior inteiro em {values}? Responda só com o inteiro.", str(max(values))


def count_label(rng: random.Random) -> Case:
    pattern = rng.choices(WORDS, k=16)
    target = rng.choice(pattern)
    prompt = f"Quantas vezes aparece a palavra {target} na lista [{', '.join(pattern)}]? Responda só com o inteiro."
    return prompt, str(pattern.count(target))


def fixed_offset(rng: random.Random) -> Case:
    word = "".join(rng.choices(string.ascii_uppercase, k=10))
    index = rng.randrange(1, len(word) + 1)
    prompt = f"Na sequência {word}, qual é a letra na posição {index}, contando a partir de 1? Responda só com a letra maiúscula."
    return prompt, word[index - 1]


def record_lookup(rng: random.Random) -> Case:
    keys = rng.sample(WORDS, 5)
    values = rng.sample(range(100, 1000), 5)
    lookup = dict(zip(keys, values))
    target = rng.choice(keys)
    prompt = f"Use o cadastro {', '.join(f'{k}={v}' for k, v in lookup.items())}. Qual é o valor de {target}? Responda só com o inteiro."
    return prompt, str(lookup[target])


def elapsed(rng: random.Random) -> Case:
    start = rng.randrange(6 * 60, 19 * 60)
    wait = rng.randrange(5, 241)
    end = start + wait
    prompt = f"Uma aula começa às {start//60:02}:{start%60:02} e dura {wait} minutos. Informe somente o horário de término no formato HH:MM."
    return prompt, f"{end//60:02}:{end%60:02}"


def inventory(rng: random.Random) -> Case:
    stock = rng.randrange(50, 500)
    received = [rng.randrange(8, 55) for _ in range(3)]
    sent = [rng.randrange(5, 23) for _ in range(2)]
    broken = rng.randrange(2, 12)
    prompt = (
        f"Um estoque começa com {stock} peças. Recebe três lotes de {received[0]}, "
        f"{received[1]} e {received[2]} peças e envia dois pedidos de {sent[0]} e {sent[1]} peças. "
        f"Depois descarta {broken} peças. Quantas peças restam? Responda só com o inteiro."
    )
    return prompt, str(stock + sum(received) - sum(sent) - broken)


def linear_system(rng: random.Random) -> Case:
    x, y = rng.sample(range(2, 90), 2)
    a, b = rng.sample(range(2, 12), 2)
    c, d = rng.sample(range(2, 12), 2)
    while a * d == b * c:
        c, d = rng.sample(range(2, 12), 2)
    prompt = (
        f"Encontre x e y que satisfazem {a}x + {b}y = {a*x+b*y} "
        f"e {c}x + {d}y = {c*x+d*y}. Responda no formato x,y, sem espaços."
    )
    return prompt, f"{x},{y}"


def graph_distance(rng: random.Random) -> Case:
    edges = {(a, b): rng.randrange(1, 31) for a, b in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]}
    dist = [0] + [float("inf")] * 4
    for (start, end), weight in sorted(edges.items()):
        dist[end] = min(dist[end], dist[start] + weight)
    text = ", ".join(f"{chr(65+a)}→{chr(65+b)}:{w}" for (a, b), w in edges.items())
    prompt = f"Cada seta informa o custo de uma aresta dirigida: {text}. Qual é o custo mínimo de A a E? Responda só com o inteiro."
    return prompt, str(int(dist[4]))


def schedule(rng: random.Random) -> Case:
    durations = [rng.randrange(3, 45) for _ in range(7)]
    # A starts with B. C depends on A; D on A and B; E on C and D;
    # F on B; G on E and F. There are no resource constraints.
    a, b, c, d, e, f, g = durations
    finish_e = max(a + c, max(a, b) + d) + e
    elapsed_minutes = max(finish_e, b + f) + g
    prompt = (
        "Há recursos ilimitados e tarefas prontas começam imediatamente no minuto 0 ou assim que todas as dependências terminarem. "
        f"Durações em minutos: A={a}, B={b}, C={c}, D={d}, E={e}, F={f}, G={g}. "
        "A e B não dependem de ninguém. C espera A. D espera A e B. E espera C e D. "
        "F espera B. G espera E e F. Em qual minuto G termina? Responda só com o inteiro."
    )
    return prompt, str(elapsed_minutes)


def ranked_filter(rng: random.Random) -> Case:
    labels = rng.sample(WORDS, 7)
    values = [rng.randrange(40, 101) for _ in labels]
    ages = [rng.randrange(10, 47) for _ in labels]
    threshold = sorted(ages)[2]
    rows = list(zip(labels, values, ages))
    valid = [row for row in rows if row[2] >= threshold]
    winner = sorted(valid, key=lambda row: (-row[1], row[0]))[1][0]
    text = ", ".join(f"{name}:{score}/{age}" for name, score, age in rows)
    prompt = (
        f"Cada entrada tem o formato nome:pontos/idade ({text}). Use apenas entradas com idade "
        f"igual ou maior que {threshold}. Ordene por pontos decrescentes, desempatando em ordem "
        "alfabética crescente. Responda só com o nome na segunda posição."
    )
    return prompt, winner


def spreadsheet(rng: random.Random) -> Case:
    rows = [[rng.randrange(-20, 50) for _ in range(4)] for _ in range(4)]
    diagonal = sum(rows[i][i] for i in range(4))
    reverse_diagonal = sum(rows[i][3-i] for i in range(4))
    prompt = (
        f"Considere a matriz {rows}. Some a diagonal principal e subtraia a soma da diagonal "
        "secundária. Responda só com o inteiro."
    )
    return prompt, str(diagonal - reverse_diagonal)


def ledger(rng: random.Random) -> Case:
    names = rng.sample(WORDS, 4)
    initial = dict(zip(names, rng.sample(range(160, 241), len(names))))
    balance = dict(initial)
    operations = []
    for _ in range(7):
        source, target = rng.sample(names, 2)
        value = rng.randrange(3, min(22, balance[source]) + 1)
        balance[source] -= value
        balance[target] += value
        operations.append(f"{source} envia {value} para {target}")
    target = rng.choice(names)
    prompt = (
        f"Saldos iniciais: {', '.join(f'{k}={v}' for k, v in initial.items())}. "
        f"Transferências em ordem: {'; '.join(operations)}. Qual é o saldo final "
        f"de {target}? Responda só com o inteiro."
    )
    return prompt, str(balance[target])


def adjacent_constraints(rng: random.Random) -> Case:
    codes = rng.sample(string.ascii_uppercase, 5)
    solution = rng.sample(codes, len(codes))
    a, b, c, d, e = solution
    prompt = (
        f"Organize {', '.join(sorted(codes))} em uma fila da esquerda para a direita. "
        f"{b} fica imediatamente à direita de {a}. {d} fica imediatamente à direita de {c}. "
        f"{b} está à esquerda de {c}. {e} está à direita de {d}. "
        "Responda com a sequência de letras maiúsculas sem separadores."
    )
    return prompt, "".join(solution)


def recurrence(rng: random.Random) -> Case:
    x, y = rng.sample(range(-8, 9), 2)
    a = rng.randrange(2, 6)
    b = rng.randrange(1, 4)
    values = [x, y]
    for _ in range(4):
        values.append(a * values[-1] - b * values[-2])
    prompt = (
        f"Uma sequência começa com u(1)={x} e u(2)={y}. Para cada n≥3, "
        f"u(n)={a}×u(n−1)−{b}×u(n−2). Calcule u(6) e responda só com o inteiro."
    )
    return prompt, str(values[-1])


def state_machine(rng: random.Random) -> Case:
    start = "".join(rng.sample(string.ascii_uppercase, 8))
    shift = rng.randrange(1, len(start))
    index_a, index_b = rng.sample(range(len(start)), 2)
    state = list(reversed(start))
    state = state[shift:] + state[:shift]
    state[index_a], state[index_b] = state[index_b], state[index_a]
    result = "".join(state[1:-1])
    prompt = (
        f"Comece com {start}. Inverta a sequência. Mova as {shift} primeiras letras "
        "para o fim, mantendo a ordem entre elas. Na sequência atual, troque as letras nas "
        f"posições {index_a+1} e {index_b+1} (contando a partir de 1). Elimine a primeira "
        "e a última letra. Responda só com a sequência resultante em maiúsculas."
    )
    return prompt, result


FAMILIES: dict[str, tuple[tuple[str, Generator], ...]] = {
    "simple": (
        ("soma_inteira", add),
        ("subtracao_inteira", subtract),
        ("produto", multiply),
        ("resto", remainder),
        ("progressao_aritmetica", sequence),
        ("maximo", maximum),
        ("contagem", count_label),
        ("indice", fixed_offset),
        ("registro", record_lookup),
        ("horario", elapsed),
    ),
    "complex": (
        ("estoque", inventory),
        ("sistema_linear", linear_system),
        ("caminho_minimo", graph_distance),
        ("dependencias_de_tarefas", schedule),
        ("filtro_e_ranking", ranked_filter),
        ("diagonais", spreadsheet),
        ("transferencias", ledger),
        ("restricoes_de_ordem", adjacent_constraints),
        ("recorrencia", recurrence),
        ("transformacoes_de_estado", state_machine),
    ),
}


def family_rng(seed: int, name: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{name}".encode()).digest()
    return random.Random(int.from_bytes(digest, "big"))


def make_questions(seed: int) -> list[dict[str, str]]:
    rows = []
    seen = set()
    for difficulty, families in FAMILIES.items():
        case_number = itertools.count(1)
        for family, generate in families:
            rng = family_rng(seed, family)
            added = 0
            for _ in range(1000):
                prompt, answer = generate(rng)
                if prompt in seen:
                    continue
                seen.add(prompt)
                rows.append({
                    "id": f"{difficulty}-{next(case_number):04}",
                    "difficulty": difficulty,
                    "family": family,
                    "prompt": prompt,
                    "answer": answer,
                })
                added += 1
                if added == FIFTY:
                    break
            if added != FIFTY:
                raise RuntimeError(f"Could not generate distinct questions for {family}")
    return rows


def filler_documents(seed: int, name: str) -> str:
    rng = family_rng(seed, name)
    places = ("no balcão central", "na sala do arquivo", "na oficina", "no pátio", "na sala de leitura")
    subjects = ("as prateleiras", "os envelopes", "as etiquetas", "os cadernos", "os armários")
    actions = ("contou", "fotografou", "reorganizou", "anotou o estado de", "realocou")
    outcomes = (
        "o corredor ficou livre para circulação",
        "a equipe concluiu a conferência na rotina prevista",
        "a revisão visual ficou anotada no caderno do turno",
        "o acesso permaneceu dentro do horário informado",
        "os itens ficaram em uma mesa de apoio até a manhã seguinte",
    )
    templates = (
        "Diário de turno {number}. A equipe {action} {subject} {place}. O relatório de rotina registrou que {outcome}.",
        "Comunicado de vistoria {number}. A verificação abrangeu {subject} {place}. O assistente {action} os materiais e confirmou que {outcome}.",
        "Memória de reunião {number}. O painel discutiu {subject} {place}. Antes do encerramento, um integrante {action} os materiais e observou que {outcome}.",
        "Giro de manutenção {number}. A equipe permaneceu {place} e {action} {subject}. Na ficha geral de serviço constou que {outcome}.",
    )
    documents = []
    for number in rng.sample(range(100_000, 999_999), 256):
        documents.append(
            rng.choice(templates).format(
                number=number,
                place=rng.choice(places),
                subject=rng.choice(subjects),
                action=rng.choice(actions),
                outcome=rng.choice(outcomes),
            )
        )
    return "\n".join(documents) + "\n"


def make_contexts(seed: int) -> list[dict]:
    rng = family_rng(seed, "long_context")
    labels = list(dict.fromkeys(
        "".join(rng.sample(string.ascii_uppercase, 8)) for _ in range(40)
    ))
    first, second, third, key_a, key_b, key_c, alias, ref, fake_box_a, fake_box_b, seal, fake_seal_a, fake_seal_b, item_a, item_b, valid_a, valid_b, valid_high, cancelled = rng.sample(labels, 19)
    return [
        {
            "id": "context-early",
            "pattern": "single_exact_lookup",
            "seed": seed,
            "target_tokens": 1_000_128,
            "filler": filler_documents(seed, "early_filler"),
            "inserts": [
                {"fraction": 0.01, "text": f"REGISTRO OFICIAL {key_a}: código {first}.\n"},
                {"fraction": 0.70, "text": f"REGISTRO OFICIAL {key_b}: código {second}.\n"},
                {"fraction": 0.99, "text": f"REGISTRO OFICIAL {key_c}: código {third}.\n"},
            ],
            "query": f"Qual é o código do REGISTRO OFICIAL {key_a}? Responda só com o código em maiúsculas.",
            "answer": first,
        },
        {
            "id": "context-cross-reference",
            "pattern": "distant_two_hop_lookup",
            "seed": seed,
            "target_tokens": 1_000_256,
            "filler": filler_documents(seed, "cross_reference_filler"),
            "inserts": [
                {"fraction": 0.02, "text": f"ÍNDICE OFICIAL: o nome {alias} aponta para a caixa {ref}.\n"},
                {"fraction": 0.50, "text": f"CAIXA OFICIAL {fake_box_a}: selo {fake_seal_a}.\n"},
                {"fraction": 0.83, "text": f"CAIXA OFICIAL {ref}: selo {seal}.\n"},
                {"fraction": 0.96, "text": f"CAIXA OFICIAL {fake_box_b}: selo {fake_seal_b}.\n"},
            ],
            "query": f"Siga o ÍNDICE OFICIAL para o nome {alias}. Qual é o selo da caixa identificada? Responda só com o selo em maiúsculas.",
            "answer": seal,
        },
        {
            "id": "context-versioned",
            "pattern": "highest_uncancelled_version_lookup",
            "seed": seed,
            "target_tokens": 1_000_384,
            "filler": filler_documents(seed, "versioned_filler"),
            "inserts": [
                {"fraction": 0.04, "text": f"REVISÃO OFICIAL de {item_a}: versão 29, lacre {valid_high}.\n"},
                {"fraction": 0.48, "text": f"REVISÃO OFICIAL de {item_a}: versão 8, lacre {valid_a}.\n"},
                {"fraction": 0.92, "text": f"REVISÃO OFICIAL de {item_a}: versão 18, lacre {valid_b}.\n"},
                {"fraction": 0.98, "text": f"REVISÃO OFICIAL de {item_a}: versão 35, lacre {cancelled}.\nCANCELAMENTO OFICIAL de {item_a}: a versão 35 perdeu a validade.\n"},
                {"fraction": 0.99, "text": f"REVISÃO OFICIAL de {item_b}: versão 37, lacre {valid_a}.\n"},
            ],
            "query": f"Ignore versões canceladas. Entre as REVISÕES OFICIAIS de {item_a}, qual é o lacre da versão válida de maior número? Responda só com o lacre em maiúsculas.",
            "answer": valid_high,
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    questions = make_questions(args.seed)
    contexts = make_contexts(args.seed)
    question_path = args.output / "questions.jsonl"
    with question_path.open("w", encoding="utf-8") as stream:
        for row in questions:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    context_path = args.output / "context.json"
    context_path.write_text(json.dumps(contexts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"questions": len(questions), "context_specs": len(contexts), "seed": args.seed}))


if __name__ == "__main__":
    main()
