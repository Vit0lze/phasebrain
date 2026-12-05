# PhaseBrain: dez hipóteses em jobs separados

Pacote de protótipos de referência para as dez propostas anexadas. Cada job tem um módulo próprio e `run(job, output, deadline)`, conforme o contrato atual de `phasebrain_t4.workflow.run_stage`. Os componentes mecânicos mais específicos são mantidos em classes separadas; o que elas compartilham é apenas o backbone causal em bytes, o treinamento PyTorch, o checkpoint e a persistência.

Este pacote **não está pronto para entrar como etapa selecionável**. Todos os jobs retornam `status="partial"`: ainda faltam o avaliador oficial de 1.000 perguntas com logits e traces completos, a suíte completa de sondas de cada arquitetura e um recibo medido de tempo ponta a ponta numa NVIDIA T4. `run_stage` só escreve `complete.json` se os três indicadores forem verdadeiros; nenhum manifesto foi criado nem tempo foi inventado.

## Arquivos e posição

Copie os arquivos para estes caminhos no repositório PhaseBrain:

```text
phasebrain_t4/architectures/__init__.py
phasebrain_t4/architectures/runtime.py
phasebrain_t4/architectures/tear.py
phasebrain_t4/architectures/cantus.py
phasebrain_t4/architectures/lr_llm.py
phasebrain_t4/architectures/cadenza.py
phasebrain_t4/architectures/litoteca.py
phasebrain_t4/architectures/prumo.py
phasebrain_t4/architectures/c3.py
phasebrain_t4/architectures/popperlm.py
phasebrain_t4/architectures/contrato.py
phasebrain_t4/architectures/tlm.py
scripts/pilot_architecture.py
tests/test_hypothesis_models.py
queue_draft.json
```

`queue_draft.json` fica fora de `manifests/etapa_*.json` de propósito. A colocação candidata é a **Etapa 0001**, com os dez jobs na ordem dos anexos. A etapa 0000 permanece como piloto reservado no fluxo atual. Só depois de cada piloto completo e da publicação do código deve ser criado `manifests/etapa_0001.json`, com o SHA de 40 caracteres do commit do código, tempos superiores medidos e recibos reais. O notebook `notebooks/02_PhaseBrain_T4_Etapas.ipynb` só mostrará a etapa quando o manifesto válido existir. O notebook de piloto atual é `notebooks/01_PhaseBrain_T4_Piloto.ipynb`; ele não integra automaticamente estes módulos.

O repositório que consultei está em `main` no commit `43a78ff72ac65c7643f69df6fff9ccb53b5d301e`. O pacote aqui não altera esse branch. Primeiro copie e publique os arquivos em um commit; depois rode o mesmo `run` na T4 e feche a integração do avaliador antes de medir o custo completo da etapa.

## Hipótese → implementação → sondas disponíveis

| Job | Mecanismo central implementado | O que ainda não está implementado/validado |
|---|---|---|
| `tear` | NRA compartilhado iterado, quatro fios persistentes, WGA por prefixo, profundidade por convergência, dois ramos fundidos por token em oscilação, cabeça auxiliar de abstenção. | MPH com offload/índice semântico, MoE plugável/streaming, internalização de harness, pesos ternários e contratos de efeito completos. |
| `cantus` | Quatro vozes com adaptadores de baixo posto, penalidade de decorrelação, refuter de três classes, gate COMMIT/HOLD/REJECT e leitura verbalizadora só do estado comprometível. | TAL é representado por slots fixos, não gerado como linguagem tipada completa; o alvo do refuter é provisoriamente UNKNOWN; falta ledger persistente transacional e currículo em cinco estágios. |
| `lr_llm` | Bancos C/W/F, dívida epistêmica por posição, recorrência proporcional à dívida, auditor PASS/FAIL/UNKNOWN e máscara de sobrevivência. | Codebooks de warrant/falsifier e ledger episódico ainda não têm treino/publicação completos; falta persistência multi-sessão e benchmark LedgerBench. |
| `cadenza` | Cantus firmus por prefixo, quatro vozes privadas, interface harmônica de baixo posto, vetor de dissonâncias e controlador CONTINUAR/PERGUNTAR/ABSTER/COMMIT. | Grafo de compromissos com decoder restrito, memória de cadências por consolidação de pesos e treino de controlador por preferência/RL. |
| `litoteca` | Núcleo compartilhado iterado, seis estratos S0–S5, responsabilidade por posição dirige profundidade, registro de anomalia, penalidade de retratado e atos de fala. | Tabelionato Merkle e erosão persistente ainda são recibos, não memória arquitetural retomada; voz de dúvida e preço do hedge não estão treinados. |
| `prumo` | Uma célula (F_\theta) compartilhada, órbita de readouts, intervalo coordenado por token, parada por convergência local e segunda órbita perturbada para checagem de bacia. | Warrant esparso ainda não tem atribuição load-bearing; política de três faixas não controla o decoder; não há garantia de ponto fixo confiável. |
| `c3` | Compromisso quantizado antes do bloco latente, três irmãos, penalidade de decorrelação, verificador de consistência e custo de retratação. | O gerador de folha não está condicionado a uma árvore persistida completa; ledger Merkle e treino por preferência ainda faltam. |
| `popperlm` | Workspace de nós claim/falsifier, prioridade de falsificação por relevância × incerteza de morte, recorrência por obrigação e gate de sobrevivência. | A DSL é apenas registrada como contrato; nenhum falsificador gerado pelo modelo é executado num sandbox neste protótipo. A saída UNKNOWN depende de uma cabeça aprendida, não da ausência real de sobreviventes. |
| `contrato` | Nós de obrigação, três testemunhas independentes, quórum 2-de-3, ledger recurrente, profundidade para pendências e gate de quitação. | Parser de intenção, tipos de obrigação, certificados verificáveis e ledger persistente; a votação por similaridade é um substituto provisório de testemunhas semânticas. |
| `tlm` | E0 LM de A; E1 congela A e treina R com BCE do erro top-1 e similaridade de cosseno para \(\partial L/\partial h\); E2 congela R e otimiza A com \(L_{LM}+\lambda E[\tau]\). O observador usa janela bidirecional local condicionada no token proposto. | E3 de atualização periódica/EMA e calibração em held-out faltam. O modelo registra ABSTAIN no metadata de tensão, mas o avaliador oficial ainda não aplica esse gate ao token de saída. |

As linhas acima descrevem o código atual e suas lacunas. Não são resultados de qualidade nem evidência de que essas hipóteses aprenderam.

## Corpus e configuração

O executor de `main` produz o corpus GSM8K congelado como JSONL em `Path(drive) / "gsm8k-train.jsonl"`, com campos `prompt` e `answer`. A configuração candidata usa `/content/drive/MyDrive/PhaseBrain/gsm8k-train.jsonl`; ajuste esse caminho se o diretório do Drive no notebook for outro. Para JSONL, o runner separa deterministicamente 10% dos registros para uma validação interna de acompanhamento. Esse recorte continua sendo parte do split `train` publicado, portanto não é holdout de avaliação. Também é aceita uma base SQLite do esquema PhaseBrain `examples(q,a,split)`.

Os dez jobs em `queue_draft.json` fixam largura 96, recorrência 4, janela 128, 512 passos e seed 41. São valores de piloto, não hyperparâmetros vencedores. Sem medição real não há `measured_upper_seconds` ou `measurement_receipt` válido.

## Rodar e retomar

Depois de copiar os arquivos ao repo e fixar o caminho do corpus, rode cada piloto isoladamente na T4:

```bash
python scripts/pilot_architecture.py \
  --job /content/drive/MyDrive/PhaseBrain/jobs/tear.json \
  --output /content/drive/MyDrive/PhaseBrain/pilot/tear \
  --budget-seconds 1800
```

O JSON de job deve ter o formato do item correspondente em `queue_draft.json`. O checkpoint `latest.pt` é salvo atomicamente a cada 16 passos, guarda assinatura da hipótese/código/configuração, otimizador, scaler, RNG e cursor; ao retomar, a assinatura precisa coincidir. Por padrão não há reserva adicional; `finalize_reserve_seconds` pode reservar tempo dentro do prazo para validação e sonda. O runner verifica o prazo entre operações, que podem ultrapassá-lo individualmente.

Para instalar/importar, o projeto requer o PyTorch já provisionado pelo notebook; a implementação não compila kernels CUDA C++ nem altera o driver do Colab. A referência é PyTorch, com AMP FP16/GradScaler e preflight de VRAM do helper oficial do projeto.

## Verificação

Verificação estática executada neste workspace:

```bash
python -m py_compile phasebrain_t4/architectures/*.py scripts/pilot_architecture.py tests/test_hypothesis_models.py
```

Resultado: passou. O smoke test de tensores, gradientes, intervenção causal de token futuro e ablação passou localmente em CPU, inclusive com largura 96 e fases E1/E2 de TLM. Também deve ser executado na sessão Colab:

```bash
python -m unittest tests.test_hypothesis_models
```

A medição T4, retomada de treino real, geração das 1.000 respostas, captura de logits/traces completos e recibo de custo continuam pendentes. Por isso, neste estado nenhum job deve ser selecionado pelo notebook de etapas.

O script retorna código 0 para um piloto parcial que atingiu os passos e concluiu a validação e a sonda locais; retorna 2 quando o prazo interrompeu esse piloto. Isso não significa que a avaliação oficial esteja completa. O prazo recebido pelo runner já deve considerar reservas externas; `finalize_reserve_seconds` é opcional e reserva tempo adicional apenas dentro desse prazo.
