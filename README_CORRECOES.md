# PhaseBrain · Correções para os pilotos Colab

Este pacote é aplicado sobre o checkout de `Vit0lze/phasebrain` na base `43a78ff72ac65c7643f69df6fff9ccb53b5d301e`. Ele reúne dez jobs da Etapa 0001, quatro da Etapa 0002 e o piloto avulso `cantus_cadencia`. Os IDs `cantus` e `cantus_cadencia` identificam implementações diferentes e têm arquivos próprios.

## Piloto individual na T4

Com o Drive montado e a T4 selecionada, coloque o ZIP em `MyDrive/PhaseBrain`. A partir da raiz do checkout, execute em uma célula Bash do Colab. O exemplo usa TEAR e guarda o job e seu checkpoint no Drive. Troque `phasebrain_job_id` para selecionar outro modelo. Para retomar, use o mesmo JSON e diretório de saída.

```bash
unzip -o /content/drive/MyDrive/PhaseBrain/phasebrain-jobs-corrigidos-colab.zip -d .
phasebrain_job_id=tear
phasebrain_output="/content/drive/MyDrive/PhaseBrain/pilotos-corrigidos/${phasebrain_job_id}"
python - "$phasebrain_job_id" <<'PY'
from pathlib import Path
import json
import sys

job_id = sys.argv[1]
drive = Path("/content/drive/MyDrive/PhaseBrain")
jobs = [
    *json.loads(Path("queue_draft.json").read_text())["jobs"],
    *json.loads(Path("queue_draft_etapa_0002.json").read_text())["jobs"],
    json.loads(Path("cantus_job.json").read_text()),
]
job = next(item for item in jobs if item["id"] == job_id)
job["corpus"] = str(drive / "gsm8k-train.jsonl")
job_file = drive / "pilotos-corrigidos" / job_id / "job.json"
job_file.parent.mkdir(parents=True, exist_ok=True)
job_file.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
PY
python scripts/pilot_architecture.py \
  --job "$phasebrain_output/job.json" \
  --output "$phasebrain_output" \
  --budget-seconds 1800
```

O exemplo pressupõe o corpus GSM8K JSONL no caminho acima. Os pilotos usam PyTorch e exigem uma T4. Assinaturas de retomada vinculam checkpoints a código, dados e configuração. Use um diretório separado para cada braço experimental e para checkpoints gerados pelas versões anteriores.

## Evidência e pendências

- 18 testes passaram em CPU com PyTorch 2.6.0. Os 15 modelos passaram por forward e backward sintéticos nas dimensões dos rascunhos. Testes dirigidos verificaram carregamento de memória preenchida, causalidade em prefixo, gates, grounding e gradientes.
- `candidate_revision` da Etapa 0002 fornece a cláusula-alvo entre os candidatos e mede revisão. `context_only` remove a cláusula das entradas, mas conserva um currículo sintético simplificado. Registre os dois braços separadamente e use um diretório de saída para cada um.
- CCE e Caução ainda precisam ligar os sinais internos à emissão. Os currículos completos e as sondas próprias continuam pendentes. Os testes de CPU não medem qualidade aprendida.
- Os arquivos de fila são rascunhos. A publicação requer código em commit fixo, medições T4 de ponta a ponta e integração de 1.000 perguntas, logits, traces e sondas. O piloto retorna status parcial mesmo após atingir a meta de atualização. Os três testes de contexto acima de 1 milhão de tokens continuam pendentes para finalistas compatíveis.
