# PhaseBrain · campanha NVIDIA T4

Abra `notebooks/01_PhaseBrain_T4_Piloto.ipynb` no Colab, conecte o
Drive, selecione NVIDIA T4 e carregue o SHA publicado. A opção
`LOCAL_SOURCE` também aceita a pasta do pacote de código extraído.
O preflight exige T4, compute capability 7.5 e identificação do
driver do host. A configuração gerenciada conserva o driver instalado.

O controle GRU utiliza GSM8K público fixado por revisão. Registra 512
passos efetivos como alvo cumulativo e usa FP16. A bateria congelada
reúne 1.000 perguntas sintéticas em português reservadas à avaliação.
Relatórios preservam respostas, logits, tensores observados, inventário
de módulos e trace CUDA. A qualidade nesse holdout caracteriza o
piloto e carrega a diferença de idioma entre treino e avaliação.

O ZIP verificado é gravado no Google Drive antes do disparo de
download. O relatório `pilot_timing.json` externo ao ZIP inclui o tempo
do próprio empacotamento e disparo. O gatilho de download não confirma
que o navegador terminou a transferência. A execução parcial preserva
checkpoints e respostas já gravados.

## Etapas após o piloto

`notebooks/02_PhaseBrain_T4_Etapas.ipynb` carrega os arquivos
`manifests/etapa_NNNN.json` de um commit publicado. Cada arquivo
contém `number`, `source_commit`, `measured_finalize_upper_seconds`
e `jobs`. Cada job tem `id`, `measured_upper_seconds` e
`measurement_receipt`. O commit do índice pode ser posterior ao
commit de execução. O campo `source_commit` fixa código e dados
de configuração, sem autorreferência.

Cada implementação fica em `phasebrain_t4/architectures/<id>.py` e
expõe `run(job, output, deadline)` por argumentos nomeados.
O job grava seu próprio checkpoint de forma atômica, salva CSV de
respostas e métricas e publica um resultado com `status="ok"`,
`questions_total=1000` e `evaluation_complete=True` somente após
a bateria completa. A etapa tem orçamento padrão de cinco horas e
admite jobs que caibam nos tempos observados, reservando margem para
persistir e empacotar.

A comparação do driver Rust mantém o mesmo workload, T4, batch,
precisão, dados e versões de espaço de usuário. Use um host T4
controlado com console e retorno ao driver oficial disponível.
Faça baseline oficial, registre perfil, valide paridade numérica e
retomada e repita as medições sob as duas condições. Trate mudanças
de usuário, firmware e kernel como fatores separados. O perfil do
baseline é o critério para priorizar qualquer kernel customizado
compilado para `sm_75`.

Os testes de contexto acima de 1 milhão de tokens ficam reservados
para finalistas com interface compatível. Uma validação na GPU e
uma revisão de traces brutos por LLM ainda são necessárias para
fechar a Etapa 0. Os recibos do piloto definem os primeiros
manifestos. O catálogo fatorial passado fica fora da meta autoral.
