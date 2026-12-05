# PhaseBrain · Referências das hipóteses 16–25

As referências abaixo isolam mecanismos e aceitam entradas pequenas e explícitas para testar o controle. Os módulos desta rodada ficam fora dos rascunhos de treino. Os textos de origem têm os nomes `16.txt` a `25.txt`.

| Arquivo de origem | Mecanismo exercitado | Camadas ainda ausentes |
|---|---|---|
| 16 · SUTURA | Reabertura do fecho de dependências, ponto fixo e abstenção | Extração de unidades, KV e reparo treinado |
| 17 · EscrowLM | Orçamento, quórum, reversão e atribuição | Máscaras de atenção, proibições aprendidas e painel treinado |
| 18 · Tensegridade | Tensão ponderada, relaxamento seletivo e decisão | Campo latente treinável e testemunhas inferidas |
| 19 · Contraponto | Metabolismo e critério de cadência | Vozes generativas, detector e executor de fala |
| 20 · MCL | Saldo, revisão fornecida externamente e adiamento para maturidade positiva | Garantia latente, acompanhamento da maturidade e treino contrastivo |
| 21 · FIADOR | Caução, dependências e revogação em cascata | Duelo aprendido, persistência e revogação por expiração |
| 22 · RATIO | Estados de obrigação, reabertura e cautela | Geração de sondas, aposentadoria em priors e aprendizagem |
| 23 · CANTUS | Divergência JS e controle de cadência | Workspace, tipos latentes de tensão, máscaras e ledger |
| 24 · Hypotheca | Pré-registro e auditoria por igualdade exata da previsão | Modelo de linguagem, auditor semântico e ledger aprendido |
| 25 · LASTRO | Reserva, materialidade e retratação | Auditores treinados e memória diferenciável |

Os testes `test_reference_16_19.py`, `test_20_22.py` e `test_refs_23_25.py` cobrem os microcasos de controle. Os testes do orquestrador usam funções substitutas e verificam o protocolo de seleção e persistência.

```bash
python -m unittest discover -s tests -p 'test_reference_16_19.py' -v
python -m unittest discover -s tests -p 'test_20_22.py' -v
python -m unittest discover -s tests -p 'test_refs_23_25.py' -v
```

O notebook `notebooks/03_PhaseBrain_Pilotos_T4.ipynb` executa exclusivamente os jobs de treino da rodada anterior, fixados no commit `5ae5d01e38ce84e327fe1bada623c0c820be18d8`. Os resultados de treino e ZIPs ficam no Drive. A avaliação oficial de 1.000 perguntas, traces completos e testes de contexto longo continuam como etapas pendentes.
