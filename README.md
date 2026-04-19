# MENARA: MEdical Natural Arabic Response Assistant

[![Paper](https://img.shields.io/badge/Paper-MDPI_MAKE_2026-blue)](https://doi.org/10.3390/make1010000)
[![Conference](https://img.shields.io/badge/Preliminary-ArabicNLP_2025-orange)](https://doi.org/10.18653/v1/2025.arabicnlp-main.27)
[![License](https://img.shields.io/badge/License-CC_BY-green)](https://creativecommons.org/licenses/by/4.0/)

A unified Arabic medical language model supporting Egyptian Arabic, Moroccan Darija, and Modern Standard Arabic — built via parameter-space model merging, without per-dialect fine-tuning.

---

## Overview

MENARA merges three independently fine-tuned Gemma 2B models into a single system:

- 🏥 A clinically grounded **medical domain model** ([Meditron3-Gemma2-2B](https://huggingface.co/OpenMeditron/Meditron3-Gemma2-2B))
- 🇪🇬 An **Egyptian Arabic** dialect specialist (fine-tuned on [Egyptian-SFT-Mixture](https://huggingface.co/datasets/MBZUAI-Paris/Egyptian-SFT-Mixture))
- 🇲🇦 A **Moroccan Darija** specialist ([Atlas-Chat](https://huggingface.co/MBZUAI-Paris/Atlas-Chat-9B))

The result is a single model capable of cross-dialect medical communication — without retraining and without catastrophic forgetting of English medical knowledge.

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

tokenizer = AutoTokenizer.from_pretrained("./menara-output")
model = AutoModelForCausalLM.from_pretrained("./menara-output")

system_prompt = (
    "You are a medical assistant. Provide clear, accurate, and detailed information "
    "about symptoms, possible conditions, and their causes. "
    "Always remind the user to consult a licensed doctor for proper diagnosis and treatment."
)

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

## Citation

```bibtex
@article{ibrahim2026menara,
  title   = {MENARA: MEdical Natural Arabic Response Assistant},
  author  = {Ibrahim, Ahmed and Hosseini, Abdullah and Helmy, Hoda and
             Arabi, Maryam and AlShareef, Aya and Lakhdhar, Wafa and Serag, Ahmed},
  journal = {Machine Learning and Knowledge Extraction},
  volume  = {1},
  year    = {2026},
  doi     = {10.3390/make1010000}
}
```

---

## Authors

**AI Innovation Lab, Weill Cornell Medicine — Qatar**

Ahmed Ibrahim · Abdullah Hosseini · Hoda Helmy · Maryam Arabi · Aya AlShareef · Wafa Lakhdhar · Ahmed Serag
