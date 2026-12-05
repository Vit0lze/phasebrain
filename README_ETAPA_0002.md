# Hipóteses 12–15: protótipos PhaseBrain para Colab

Os quatro anexos são implementados como arquiteturas e jobs separados. `commitment_models.py` contém apenas infraestrutura e classes de mecanismo, e cada módulo expõe o contrato `run(job, output, deadline)`.

## Colocação na fila

Candidata a **Etapa 0002**, na ordem dos anexos: posição 1 `cce` (12.txt), posição 2 `notario` (13.txt), posição 3 `cf` (14.txt), posição 4 `caucao` (15.txt). O arquivo `queue_draft_etapa_0002.json` fica fora do glob do notebook de propósito. Não foi criado `manifests/etapa_0002.json`: a etapa só pode ser publicada depois dos pilotos T4, da integração da avaliação oficial e dos recibos de tempo reais. Cada runner retorna `status="partial"` para impedir conclusão fictícia.

Copie todos os `.py` da pasta `phasebrain_t4/architectures/` para o mesmo caminho no repositório. O executor importa o wrapper cujo ID coincide com o job. O pacote é independente do pacote CANTUS anterior, mas pressupõe que a Etapa 0001 esteja publicada antes de avançar esta fila.

## Mapeamento dos mecanismos

| ID | Mecanismo implementado | Limite do piloto |
|---|---|---|
| `cce` | Tenor Transformer congelado durante desenvolvimento; quatro estados recorrentes com pesos compartilhados e papéis; crítica par-a-par de tensão; falha/cadência; loops acionados por tensão; memória de motivos como inicialização | Pré-treino contrapontístico, calibração de falsos PASS e política RL de compute continuam pendentes |
| `notario` | Ledger de slots com tipo, dependência e warrant; editor recorrente; alocação de loops para entradas com maior dissonância; gate e renderer que zera entradas não licenciadas; memória de precedentes | Parser não produz claims linguísticas atômicas nem warrants reais; renderer não rastreia cada claim no texto; dados de portão ainda sintéticos |
| `cf` | Três estados A/G/F no mesmo backbone; taxas assimétricas; crítica dos três intervalos; loops event-triggered priorizando F; vetor `z_F`; gate PASS/HYPOTHESIS/UNKNOWN | Supervisão de máscaras/contrafactuais e calibração de τ/B não implementadas |
| `caucao` | Slots de claim; contas separadas de suporte e ataque; stakes e maturidade; cinco atacantes; grafo de ataques; rótulos grounded IN/OUT/UNDECIDED; slashing sintético; consolidação só dos aceitos | Testemunhas são atenção ao contexto, não chamadas com proveniência; o slashing é simulado no episódio, não retroativo entre turnos; sem RL de liquidação ou sono |

O runner usa JSONL GSM8K, segmenta respostas em cláusulas e treina a saída de uma cláusula em paralelo, com uma perturbação sintética para contraponto. Isso exercita as estruturas dos protótipos, mas **não substitui** os currículos descritos nos arquivos originais nem prova redução de alucinação. Os status e traces precisam do benchmark de 1.000 perguntas, logits completos e sondas próprias antes de qualquer alegação de resultado.

## Execução e retomada

Piloto isolado (mude o arquivo JSON para o job desejado):

```bash
python scripts/pilot_architecture.py \
  --job /content/drive/MyDrive/PhaseBrain/jobs/cce.json \
  --output /content/drive/MyDrive/PhaseBrain/pilot/cce \
  --budget-seconds 1800
```

PyTorch/CUDA do notebook são usados sem trocar driver nem compilar kernel customizado. Checkpoints são gravados atomicamente a cada 16 passos e carregam modelo, otimizador, scaler, RNG, cursor, assinatura de código, dados e configuração. `py_compile` passou nos cinco módulos; nenhum teste funcional, treino real ou benchmark T4 foi executado aqui.

### Correções de sanidade e limites

O parâmetro `training_arm` escolhe `candidate_revision` (padrão, com a cláusula correta em um candidato, portanto mede revisão/reconstrução) ou `context_only` (proposta e desafio usam apenas a pergunta, sem a cláusula-alvo). Esses braços medem tarefas diferentes e devem ser avaliados separadamente. A execução exige uma GPU NVIDIA T4; retomadas redimensionam os buffers persistentes e removem do trace passos posteriores ao último checkpoint. Passos ignorados pelo GradScaler não contam como atualizações efetivas.

O Notário bloqueia a emissão livre quando nenhum slot é licenciado. Em avaliação, o gate de CF produz uma cláusula UNKNOWN fixa ou acrescenta o prefixo de hipótese conforme o status previsto; durante o treino, os logits permanecem diferenciáveis. A rotulagem grounded da Caução considera defensas indiretas, e suporte e ataque são recalculados depois de cada revisão. Esses reparos não demonstram qualidade, calibração ou fidelidade integral: os gates de CCE e Caução ainda não controlam diretamente o texto emitido, e permanecem necessárias avaliações e sondas específicas.

Os testes focados em `tests/test_repairs.py` foram executados em CPU; não constituem um treino, avaliação oficial ou medição de desempenho na T4.
