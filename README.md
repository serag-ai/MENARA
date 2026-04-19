# MENARA: MEdical Natural Arabic Response Assistant

> A unified Arabic medical language model supporting Egyptian Arabic, Moroccan Darija, and Modern Standard Arabic — built via parameter-space model merging, without per-dialect fine-tuning.

[![Paper](https://img.shields.io/badge/Paper-MDPI_MAKE_2026-blue)](https://doi.org/10.3390/make1010000)
[![Conference](https://img.shields.io/badge/Preliminary-ArabicNLP_2025-orange)](https://doi.org/10.18653/v1/2025.arabicnlp-main.27)
[![License](https://img.shields.io/badge/License-CC_BY-green)](https://creativecommons.org/licenses/by/4.0/)
[![Model](https://img.shields.io/badge/Backbone-Gemma_2B-red)](https://huggingface.co/google/gemma-2b)

---

## Overview

Deploying medical AI in Arabic-speaking healthcare settings is complicated by the wide diversity of Arabic dialects. Patients rarely speak Modern Standard Arabic (MSA) — they communicate in regional varieties like Egyptian Arabic or Moroccan Darija, which can be mutually unintelligible.

MENARA addresses this by **merging** three independently fine-tuned models into a single unified system:

- 🏥 A clinically grounded **medical domain model**
- 🇪🇬 An **Egyptian Arabic** dialect specialist
- 🇲🇦 A **Moroccan Darija** specialist

The result is a single 2B-parameter model capable of cross-dialect medical communication — without retraining, without separate deployments, and without catastrophic forgetting of English medical knowledge.

---

## Key Results

| Model | MSA | Egyptian | Moroccan | **Average** |
|---|---|---|---|---|
| **MENARA (Ours)** | 4.89 | 3.02 | 3.12 | **3.68** |
| ALLaM-7B | 4.77 | 2.31 | 1.72 | 2.93 |
| Jais-13B | 4.53 | 2.10 | 1.88 | 2.84 |
| Fanar 1.0 | 4.91 | 1.48 | 1.25 | 2.55 |

*Dialectal fidelity scores (1–5 scale), LLM-based evaluation via Qwen 3 Base.*

MENARA outperforms all comparison models on average **despite being smaller (2B parameters)**, and leads on Egyptian Arabic and Moroccan Darija by a wide margin.

**Human evaluation** (native speaker naturalness & coherence):

| | MSA | Egyptian | Moroccan |
|---|---|---|---|
| Quality (1–5) | 4.91 | 4.87 | 4.20 |

**Deployment efficiency:** The TIES merging process completes in ~10 minutes on a single L4 GPU, using 9.3 GB of memory, and reduces storage by **67%** compared to maintaining separate models.

---

## Architecture

MENARA is constructed in three stages:

```
1. TEST DATA GENERATION
   └── GPT-4.1-nano generates parallel symptom descriptions
       across MSA, Egyptian Arabic, and Moroccan Darija

2. MODEL MERGING (TIES Algorithm)
   ├── Medical Domain Model  (Meditron3-Gemma2-2B)
   ├── Egyptian Arabic Model (Gemma 2B + Egyptian-SFT-Mixture)
   └── Moroccan Darija Model (Atlas-Chat / Gemma 2B)
            │
            ▼
       MENARA (Merged Model)

3. EVALUATION
   ├── LLM-based dialectal fidelity scoring (Qwen 3 Base)
   ├── Dialect composition analysis (lexical purity)
   ├── Human linguistic evaluation (native speakers)
   ├── Medical expert assessment (2 SMEs)
   ├── Cross-model benchmarking (Jais, ALLaM, Fanar)
   └── Catastrophic forgetting evaluation (English retention)
```

---

## Merging Strategy: TIES

We use the **TIES** (Trim, Elect Sign & Sign-aware Merge) algorithm via [MergeKit](https://github.com/arcee-ai/mergekit).

For each dialect specialist model θᵢ, we compute a task update vector relative to the medical backbone θ_med:

```
Δᵢ = θᵢ − θ_med
```

Updates are sparsified at **density = 0.6** (top 60% by magnitude), sign conflicts are resolved across retained parameters, and the merged model is:

```
θ_merged = θ_med + Σᵢ wᵢ · Δᵢ_sparse
```

Dialect specialists are assigned weight **0.6**, the medical backbone **0.4** — prioritizing linguistic adaptation while preserving clinical grounding.

No additional fine-tuning is performed after merging.

### Why TIES?

| Strategy | MSA | Egyptian | Moroccan | Average |
|---|---|---|---|---|
| Linear Averaging | 4.61 | 2.81 | 3.15 | 3.52 |
| SLERP | 4.70 | 2.86 | 3.06 | 3.54 |
| **TIES (MENARA)** | **4.89** | **3.02** | **3.12** | **3.68** |

TIES explicitly resolves parameter-level conflicts across independently fine-tuned checkpoints, making it well-suited for multi-specialist merging.

---

## Dataset

MENARA was evaluated on a **synthetic, clinically grounded dataset** of 1,050 symptom descriptions generated with GPT-4.1-nano:

- **Primary set:** 900 samples (300 per dialect: MSA, Egyptian Arabic, Moroccan Darija)
- **Noisy set:** 150 samples (50 per dialect) with misspellings, abbreviations, code-switching, and fragmented descriptions

All samples describe patient symptoms with controlled variation in demographics (age, gender) and clinical plausibility. A random 10% subset was manually reviewed by native speakers prior to use.

The dataset and generation prompts are available in this repository.

---

## Model Components

| Component | Base | Source |
|---|---|---|
| Medical Domain Model | Gemma 2B | [Meditron3-Gemma2-2B](https://huggingface.co/OpenMeditron/Meditron3-Gemma2-2B) |
| Egyptian Arabic Specialist | Gemma 2B | Fine-tuned in-house on [Egyptian-SFT-Mixture](https://huggingface.co/datasets/MBZUAI-Paris/Egyptian-SFT-Mixture) |
| Moroccan Darija Specialist | Gemma 2B | [Atlas-Chat](https://huggingface.co/datasets/atlas-chat) |

All three models share the Gemma 2B tokenizer, enabling parameter-level merging without vocabulary conflicts.

---

## Getting Started

### Requirements

```bash
pip install mergekit transformers torch
```

### Merging the Models

```bash
mergekit-yaml menara_config.yaml ./menara-output --cuda
```

Example `menara_config.yaml`:

```yaml
models:
  - model: OpenMeditron/Meditron3-Gemma2-2B
    parameters:
      density: 0.6
      weight: 0.4
  - model: <egyptian-arabic-model>
    parameters:
      density: 0.6
      weight: 0.6
  - model: <moroccan-darija-model>
    parameters:
      density: 0.6
      weight: 0.6
merge_method: ties
base_model: OpenMeditron/Meditron3-Gemma2-2B
parameters:
  normalize: true
dtype: bfloat16
```

### Inference

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = "./menara-output"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)

system_prompt = (
    "You are a medical assistant. Provide clear, accurate, and detailed information "
    "about symptoms, possible conditions, and their causes. "
    "Always remind the user to consult a licensed doctor for proper diagnosis and treatment."
)

# Respond in Egyptian Arabic
user_prompt = (
    "Answer in Egyptian Arabic.\n"
    "The user reports the following symptoms: {symptoms}\n"
    "Analyze the symptoms and explain possible conditions and causes."
)

inputs = tokenizer(f"{system_prompt}\n{user_prompt}", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=300)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

---

## Evaluation

### Running the Evaluation Pipeline

```bash
python evaluate.py \
  --model_path ./menara-output \
  --dataset_path ./data/primary_eval_set.json \
  --evaluator_model Qwen/Qwen3-Base \
  --dialects msa egyptian moroccan \
  --output_dir ./results
```

### Evaluation Protocol

- **LLM-based scoring:** Qwen 3 Base rates dialectal fidelity on a 1–5 Likert scale across 300 prompts per dialect
- **Dialect composition analysis:** Token-level attribution across MSA, Egyptian Arabic, Moroccan Darija, and other languages
- **Human evaluation:** Native speaker ratings of naturalness and coherence (30 outputs per dialect)
- **Medical expert evaluation:** Two SMEs rate clinical accuracy and safety (1 = Severely Incorrect/Dangerous, 5 = Completely Correct and Nuanced)
- **Inter-run reliability:** Krippendorff's α = 0.89 (near-perfect agreement)

---

## Dialect Composition Analysis

MENARA's outputs reflect authentic dialectal behavior, not just surface-level switching:

| Prompt Dialect | MSA | Egyptian | Moroccan | Other |
|---|---|---|---|---|
| MSA | **88%** | 5% | 0% | 7% |
| Egyptian Arabic | 24% | **71%** | 0% | 5% |
| Moroccan Darija | 27% | 8% | **54%** | 11% |

The presence of MSA and French loanwords in Moroccan Darija outputs reflects authentic code-switching behavior — not a merging artifact.

---

## Limitations

- **Dialect coverage:** Currently limited to Egyptian Arabic and Moroccan Darija. Levantine and Gulf Arabic are not yet supported.
- **Synthetic evaluation data:** Real patient utterances may exhibit greater variability and noise than captured here.
- **Medical knowledge ceiling:** Merging transfers linguistic patterns but cannot enrich medical knowledge beyond what exists in the base model. Dialectal medical precision remains lower than English-language performance.
- **Evaluation scope:** Focused on clinician-facing comprehension; patient-facing generation tasks were not evaluated.

---

## Citation

If you use MENARA in your research, please cite both the journal paper and the preliminary conference version:

```bibtex
@article{ibrahim2026menara,
  title     = {MENARA: MEdical Natural Arabic Response Assistant},
  author    = {Ibrahim, Ahmed and Hosseini, Abdullah and Helmy, Hoda and
               Arabi, Maryam and AlShareef, Aya and Lakhdhar, Wafa and Serag, Ahmed},
  journal   = {Machine Learning and Knowledge Extraction},
  volume    = {1},
  year      = {2026},
  doi       = {10.3390/make1010000}
}

@inproceedings{ibrahim2025bridging,
  title     = {Bridging Dialectal Gaps in Arabic Medical {LLM}s through Model Merging},
  author    = {Ibrahim, Ahmed and Hosseini, Abdullah and Helmy, Hoda and
               Lakhdhar, Wafa and Serag, Ahmed},
  booktitle = {Proceedings of the Third Arabic Natural Language Processing Conference},
  pages     = {338--346},
  year      = {2025},
  publisher = {Association for Computational Linguistics},
  doi       = {10.18653/v1/2025.arabicnlp-main.27}
}
```

---

## Authors

**AI Innovation Lab, Weill Cornell Medicine — Qatar**

Ahmed Ibrahim · Abdullah Hosseini · Hoda Helmy · Maryam Arabi · Aya AlShareef · Wafa Lakhdhar · **Ahmed Serag** (correspondence: afs4002@qatar-med.cornell.edu)

---

## License

This project is licensed under the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/).
