# Reinforcement-Guided Grounded Multi-VQA (RG-MVQA) Evaluation 

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Framework: PyTorch](https://img.shields.io/badge/Framework-PyTorch-orange.svg)](https://pytorch.org/)

This repository contains the official implementation for the paper: **Reinforcement-Guided Grounded Multi-VQA Evaluation for Hallucination Detection in Text-to-Image Models**.

Text-to-image (TTI) models generate visually stunning outputs but frequently suffer from hallucinations—producing visually plausible images that are unfaithful to real-world facts.This project introduces the **RG-MVQA** framework, which enhances the static I-HallA benchmark by conceptualizing prompt selection as a multi-armed bandit problem. By utilizing an $\epsilon$-greedy reinforcement learning (RL) policy, the framework dynamically selects the most informative evaluation prompts based on reward history to expose hallucination patterns across different image categories[history and science].

**Base Paper:** I-HallA: Evaluating Image Hallucination in Text-to-Image Generation with Question-Answering (https://arxiv.org/abs/2409.12784)

---

## Key Features

* **Dynamic RL-Driven Evaluation:** Replaces static evaluation with an $\epsilon$-greedy policy that learns optimal prompt strategies on the fly.
* **Multi-Prompt Library:** Investigates factual grounding through 5 distinct semantic lenses:
    * `prompt_a` (Direct Object Identification): Noun-level grounding and entity verification.
    * `prompt_b` (Attribute Verification): Checks shape, color, size, material, and style.
    * `prompt_c` (Relational & Compositional): Analyzes part-whole structures and spatial relationships.
    * `prompt_d` (Numerical Accuracy): Validates counts, measurements, and dates.
    * `prompt_e` (Domain-Specific Knowledge): Probes deep contextual facts (e.g., physical laws).
* **Multi-VQA Consensus:** Utilizes GPT-4 Omni (GPT-4o) as an advanced VQA judge to calculate semantic equivalence and assign graded rewards ($r \in \{0, 1, 2\}$).

---

## Methodology

![Methodology Diagram](assets/RL_methodology.png)

The prompt selection is modeled as a non-stationary multi-armed bandit problem. The action space consists of the five prompt templates ($A = \{prompt\_a, \dots, prompt\_e\}$). 

With an exploration rate of $\epsilon=0.10$, the agent updates its value estimates using the incremental sample mean:

$$Q(a) \leftarrow Q(a) + \frac{1}{N(a)}(r - Q(a))$$

Where $N(a)$ is the selection count for a specific prompt. The final factuality score represents the proportion of correct VQA answers, normalized by the maximum possible reward.

---

## Main Results

Our evaluation spanned major TTI models, including DALL-E 3, SD v1.4, SD v1.5, SD v2.0, and SDXL, tested across History and Science categories under 'Normal' and 'Weird' (compositionally complex) conditions.

### Factuality Scores (DALL-E 3)
Factuality degrades significantly when models are presented with unusual compositional constraints.

| Category | Condition | Final Score | Best Prompt |
| :--- | :--- | :--- | :--- |
| History | Normal | **0.888** | `prompt_a` |
| Science | Normal | 0.878 | `prompt_c` |
| History | Weird | 0.720 | `prompt_c` |
| Science | Weird | 0.786 | `prompt_c` |

*Data extracted from RG-MVQA Evaluation*

### Stable Diffusion Plateau
Evaluated under the History-Weird condition, the Stable Diffusion family exhibited a performance plateau (~65%), indicating a persistent factuality gap compared to DALL-E 3's RLHF-aligned architecture[cite: 22, 215, 224]. 

| Model | Accuracy (%) | Valid Samples |
| :--- | :--- | :--- |
| SD v1.4 | 65.36 | 612 |
| SD v1.5 | 65.36 | 534 |
| SD v2.0 | 65.04 | 349 |
| SDXL | 64.77 | 298 |

*Data extracted from SD Model Accuracy*

**Key Finding:** `prompt_a` is highly effective for standard historical imagery, but `prompt_c` heavily dominates when abstract reasoning, science, or complex compositions are involved.

---

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/usman619/RL_guided_I-HallA.git](https://github.com/usman619/RL_guided_I-HallA.git)
   cd RL_guided_I-HallA
   ```
2. **Install dependencies:**
This project relies on Python 3.10 and requires the Hugging Face diffusers library for local Stable Diffusion generation.
    ```bash
        pip install -r requirements.txt
    ```
3. **Environment Variables:**
Set up your .env file with the required API keys for generation and VQA judging:
    ```bash
        OPENAI_API_KEY=your_openai_api_key_here
        OPENROUTER_API_KEY=your_openrouter_api_key_here
    ```
---
### Usage
To run the RL-guided evaluation pipeline on a specific dataset and model, execute the main script. The framework will automatically handle the $\epsilon$-greedy prompt exploration, reward calculation, and history logging.
```bash
python run.py \
  --category ["history","science"] \
  --agent_name EvaluationAgent \
  --use_rl \
  --model_version ["dalle-3", "sd-v1-4", "sd-v1-5", "sd-v2-0", "sd-xl"] \
  --image_type ["normal", "weird"]
```
The RL policy state is maintained in-memory and serialized for post-hoc analysis upon completion.  

