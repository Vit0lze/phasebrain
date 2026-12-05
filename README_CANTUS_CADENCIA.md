# CANTUS — protótipo PhaseBrain para Colab T4

Este pacote implementa a hipótese do `11.txt` como protótipo de Fase 1, com geração por cláusula/cadência, duas vozes com a mesma espinha recorrente e papéis distintos, Cantus Firmus tipado, Livro de Dissonâncias, controlador de ação, portão de saída determinístico e memória de motivos por late interaction. O módulo não usa atenção, RAG, dois modelos separados nem geração token a token como unidade de decisão.

## Colocação

Copie `phasebrain_t4/architectures/cantus_cadencia.py` para o repositório PhaseBrain no mesmo caminho. O executor importa `phasebrain_t4.architectures.cantus_cadencia` e chama `run(job, output, deadline)`. O job está em `cantus_job.json`.

O ID independente é `cantus_cadencia`; o `cantus` da Etapa 0001 permanece distinto. A posição na fila ainda não foi definida; não substitua o job existente. Use a configuração de `cantus_queue_position.json`. Não crie ainda `manifests/etapa_0001.json`: o módulo devolve `status="partial"` intencionalmente até a integração da avaliação completa e uma medição T4 real; sem isso a etapa não pode ser selecionada pelo notebook.

O README do pacote de dez hipóteses registra como base consultada `main` no commit `43a78ff72ac65c7643f69df6fff9ccb53b5d301e`. O checkout vivo do executor não está incluído neste pacote, então confirme `workflow.py`, `colab_ui.py` e o notebook de etapas nesse repositório antes de publicar.

## Correspondência hipótese → código

| Mecanismo da hipótese | Implementação | Limite atual |
|---|---|---|
| Cadência como unidade | `encode`, `split_cadences`, `decode_cadence`: a cabeça emite slots de uma cláusula inteira em paralelo | A avaliação de produção ainda precisa chamar o portão uma vez por cláusula |
| Notário e Cantus Firmus | `encode_context`, `notary`, `slot_type`, `close_cadence`; atualização lenta apenas ao fechar uma cláusula resolvida | Slots fixos substituem uma extração estruturada completa de entidades/compromissos |
| Proponente e Contraproponente | `role`, `voice`, `forward_cadence`: uma `GRUCell` compartilhada e duas incorporações de papel | O currículo adversarial ainda é sintético e curto |
| Livro de Dissonâncias | `interval`, `status`, `dissonance_ledger.jsonl`: tipo, tensão e estado por cadência | AUROC preditivo de erro ainda não medido |
| Controle de profundidade | `controller`: seis ações condicionadas por estado e orçamento | A política ainda não dirige rodadas extras nem esclarecimento em ciclo de inferência |
| Portão de Cadência | `gate_cadence`: afirmação passa apenas em `RESOLVED` com tensão baixa; `HYPOTHESIS` é marcada; `UNKNOWN` vira pergunta/abstenção | O avaliador oficial precisa aplicar este gate na saída real |
| Memória de Motivos | `motive_keys/values`, `consolidate_motive` e recuperação late interaction | Poda, validação contra viés e destilação em adaptadores ficam para Fase 3 |
| Retomada | `latest.pt` atômico contém assinatura, modelo, otimizador, scaler, RNG, cursor e firmus por pergunta | Ainda requer teste de interrupção na T4 |

## Treino, retomada e saída

O módulo aceita JSONL com campos `prompt` (ou `question`) e `answer`. Ele cria exemplos de cadência a partir das respostas e gera falsificadores sintéticos por troca numérica, negação ou alteração de escopo. A configuração candidata usa 512 passos, largura 96, profundidade recorrente 4, seed 41 e reserva 900 segundos para finalização, em T4 CUDA/FP16 com acumulação de perdas em FP32. O piloto não representa as Fases 2 e 3 nem mede a hipótese central.

O executor deve chamar o ponto de entrada normal. Para um piloto isolado compatível com o helper do projeto:

```bash
python scripts/pilot_architecture.py \
  --job /content/drive/MyDrive/PhaseBrain/cantus_job.json \
  --output /content/drive/MyDrive/PhaseBrain/pilot/cantus \
  --budget-seconds 1800
```

Copie o JSON de job do pacote para o Drive antes de rodar. O checkpoint `latest.pt` retoma somente quando a assinatura de job, código e corpus coincide. Métricas de campanha devem ficar `partial` até haver as 1.000 perguntas, logits, traces completos, sondas de tensão/ablação e recibo superior de tempo ponta a ponta. Só então publique o manifesto com SHA completo e tempos medidos.

## Evidência deste pacote

Os testes dirigidos em CPU cobrem forward/backward, memória de motivos, gate e reconciliação do ledger. Nenhum treino em CUDA ou medição T4 é alegado. O alvo está presente em um dos candidatos, a contraproposta é treinada para reproduzir sua entrada, e o gate não está integrado ao avaliador; isso não demonstra geração a partir apenas do contexto. Os tipos dos slots usam uma atribuição fixa cíclica, não extração semântica. O caminho CUDA não compila kernel customizado; usa PyTorch como referência até que um gargalo medido justifique otimização CUDA C++ com paridade demonstrada.
