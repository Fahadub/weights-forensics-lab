# weights-forensics-lab

Empirical experiments on neural network weights across scales from 17.7K to 27B parameters (`GlassGPT-17.7K`, custom Arabic `360K`/`1.05M`/`1.18M`, `Qwen2.5-0.5B`, `Qwen3.8-27B`, and `FahadPrimeX-b27` LoRA). All runs executed on CPU.

## Structure

| Directory | Scale | Focus | Key Measured Results |
|---|---|---|---|
| `01_memorization_circuits_1m` | 1.05M | Weight tracking, Procrustes, induction circuits, ROME, MEMIT, AlphaEdit, SAE | Procrustes `0.879`; induction circuit `96%`; ROME `99.94%` |
| `02_generalization_360k` | 360K | Memorization vs generalization, block transplant, SAE steering | Held-out acc `49.4%`; `7x` induction heads; transplant `76-84%` |
| `03_arabic_bpe_1m` | 1.18M | Arabic BPE-512 model + fluent SAE steering | 352K-char corpus, fluent token-level steering |
| `04_glassbox_17k` | 17.7K | Fully inspectable 4-head, 192-neuron transformer | Held-out `45.9%` vs trigram `40.8%`; 100% heads/neurons mapped |
| `05_qwen500m_surgery` | 494M | Causal tracing + surgical ROME + Arabic steering | Layer-21 fix (`78.4%`), `7/7` controls intact, `dPPL = -0.001` |
| `06_qwen27b_anatomy_rome` | 27B | 256-module LoRA anatomy + live Rank-1 ROME GGUF (`88.3 KB`) | Single-fact flip on `Qwen3.8-27B`, `5/5` controls preserved |
| `07_training_data_forensics` | 17.7K -> 27B | Verbatim extraction, domain fingerprinting, MIA | `0%` verbatim up to 494M vs `50%` overfit / `66.7%` iconic 27B; MIA AUC `1.000`; blind LoRA rank `#1 threejs_3d`, `#2 python_code` |
| `08_analytical_weight_translator` | 17.7K -> 27B | Tuned Lens + direct `W_down[:, j]` decoding + live dual-pole causal tests | 494M Tuned Lens `-70.0%` KL, `100% Hit@1`; 27B `4/4` (`100%`) dual-pole live verification (`88.3 KB` GGUF probes) |
| `09_weight_to_text` | 17.7K -> 27B | Direct weight-to-text decoding + Native Late-Layer Patchscopes + interactive atlas | 17.7K nonlinear transcoder `100%` (`96/96` held-out); 494M Patchscopes `100%` (`12/12`, ROC-AUC `1.000`); 27B `100%` (`160/160` rollouts) |
| `figures` | — | Standalone English summary figures | 9 PNG charts (`175 dpi`) |

## Reproduce

```bash
pip install -r requirements.txt

# Small-scale runs (weights and datasets included in repo: 17.7K, 360K, 1.05M, 1.18M)
python 07_training_data_forensics/stage1_17k.py
python 08_analytical_weight_translator/stage1_17k_translator.py
python 09_weight_to_text/stage1_17k_weight2text.py

# 494M runs (auto-downloads Qwen/Qwen2.5-0.5B from Hugging Face)
python 08_analytical_weight_translator/stage2_494m_translator.py
python 09_weight_to_text/stage2_494m_patchscopes.py

# 27B runs (point env vars to local Qwen3.8-27B GGUF and llama-server binary)
export QWEN27B_DIR=/path/to/qwen27b_dir
export QWEN27B_GGUF_NAME=qwen3.8-27b-Q4_K_M.gguf
export LLAMA_SERVER_BIN=/path/to/llama-server
python 08_analytical_weight_translator/verify_live_27b_probes.py
python 09_weight_to_text/stage3_27b_weight2text.py
```

The five `88.3 KB` GGUF surgical/probe adapters (`06_qwen27b_anatomy_rome/surgical_rome_27b_L63.gguf` and `08_analytical_weight_translator/artifacts/probe_live_*.gguf`) can also be loaded directly via `llama-server --lora`.

## Key Figures

![Weight-to-Text 100% Held-Out Verification](figures/w2t_fig05_100pct_en.png)

![Analytical Weight Translator Ladder](figures/trans_fig04.png)

![Training-Data Forensics Ladder](figures/forensics_fig05.png)

## Interactive Atlas

Open `09_weight_to_text/weight2text_atlas.html` locally in any browser (offline, self-contained).
