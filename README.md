# A Novel Hierarchical Integration Method for Efficient Model Merging in Medical LLMs

[![IEEE Smart IoT 2025](https://img.shields.io/badge/IEEE-Smart%20IoT%202025-blue)]([https://ieeexplore.ieee.org/](https://ieee-smartiot.org/pdf/IEEE%20SmartIoT2025-Full%20Program.pdf))
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![HuggingFace](https://img.shields.io/badge/🤗-Models-yellow)](https://huggingface.co/Prakrit338)

> **Published in IEEE Smart IoT 2025** | Official implementation of hierarchical model merging with Optimal Transport alignment for medical LLMs

**Authors**: Prakrit Timilsina¹, Anuj Nepal², Rajan Kadel³, Robin Doss²  
¹ Think for Tech, Kathmandu, Nepal  
² Deakin Cyber Research and Innovation Centre, Deakin University, Australia  
³ Melbourne Institute of Technology, Australia

## 📋 Overview

This repository contains the official implementation of our paper **"A Novel Hierarchical Integration Method for Efficient Model Merging in Medical LLMs"** published in **IEEE Smart IoT 2025**. 

We systematically evaluate six parameter-space merging techniques applied to medical LLMs and introduce a novel hierarchical method that combines selective Optimal Transport (OT) alignment for attention layers with cosine similarity-weighted interpolation. Our approach addresses permutation variance while minimizing computational overhead for edge deployment scenarios in distributed healthcare IoT environments.

### Models Used
- **Base**: `mistralai/Mistral-7B-Instruct-v0.1` (~14GB)
- **Medical Model A**: `BioMistral/BioMistral-7B` (~14GB)
- **Medical Model B**: `TachyHealthResearch/Mistral-7B-Instruct-v0.1-Medical-Finetune` (~14GB)

### Merging Methods Evaluated
1. **Task Arithmetic** - Task vector composition with weight 0.5
2. **Linear Averaging** - Simple weight interpolation (50/50)
3. **DARE-TIES** - Drop And REscale with TIES (density=0.6)
4. **DELLA** - Layer-wise optimal transport alignment
5. **Breadcrumbs** - Sparse merging with breadcrumb trails
6. **Hierarchical (Ours)** - Selective OT alignment for attention + cosine similarity weighting/optimal transport

## 📊 Main Results

Evaluation on medical benchmarks (5-shot, bfloat16 precision, A100 GPU):

| Method | MedQA (4-opt) | MMLU Prof Med | PubMedQA | Average |
|--------|---------------|---------------|----------|---------|
| **Task Arithmetic** | **45.80%** | 56.99% | **77.20%** | **59.99%** 🥇 |
| **Linear** | **45.80%** | 56.99% | 77.00% | 59.93% 🥈 |
| Base (Mistral) | 42.97% | **59.56%** | 75.80% | 59.44% 🥉 |
| **Hierarchical (Ours)** | 45.01% | 54.78% | 73.40% | 57.73% |
| BioMistral | 44.93% | 54.41% | 73.60% | 57.65% |
| TachyHealth | 42.89% | 53.31% | 74.00% | 56.73% |
| DARE-TIES | 36.45% | 44.85% | 68.60% | 49.97% |

📄 **See [RESULTS.md](RESULTS.md) for detailed analysis, standard errors, and insights**

### Key Findings
- Simple interpolation methods (Linear, Task Arithmetic) achieved best performance
- Base Mistral-7B surprisingly competitive on medical tasks
- Hierarchical merge with attention alignment showed promise but didn't outperform simpler methods
- DARE-TIES significantly underperformed (density parameter likely too aggressive)

## 🏗️ Repository Structure

```
medical-llm-merge/
├── README.md                           # This file
├── RESULTS.md                          # Detailed results & analysis
├── requirements.txt                    # Python dependencies
├── LICENSE                             # MIT License
├── Aaile_samma__ko_nice.ipynb         # Original research notebook
│
├── configs/                            # MergeKit YAML configurations
│   ├── linear.yaml                     # Linear interpolation
│   ├── slerp_final.yaml               # SLERP
│   ├── task_arith.yaml                # Task Arithmetic
│   └── uniform_dare_ties_fixed.yaml   # DARE-TIES
│
├── scripts/                            # Execution scripts
│   ├── create_yaml.py                 # Generate merge configs
│   ├── run_merges.sh                  # Run baseline merges
│   ├── run_eval.sh                    # Run evaluations
│   └── parse_results.py               # Parse eval results to CSV
│
└── src/medmerge/                       # Core Python package
    ├── __init__.py                     # Package initialization
    ├── env.py                          # GPU detection & environment utilities
    ├── paths.py                        # Path management
    ├── utils.py                        # General utilities
    ├── merge_yaml.py                   # YAML config generation
    ├── merge_baselines.py              # Baseline merge commands
    ├── hierarchical_merge.py           # ⭐ Hierarchical merge (our method)
    ├── eval.py                         # Evaluation orchestration
    └── parse_results.py                # Results parsing
```

## 🚀 Quick Start

### Hardware Requirements
- **GPU**: NVIDIA A100 (40GB VRAM) or equivalent
- **RAM**: 128GB+ (for hierarchical merge)
- **Storage**: ~150GB (models + outputs)
- **Platform**: Linux (tested on Ubuntu via Google Colab)

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/medical-llm-merge.git
cd medical-llm-merge

# Install dependencies
pip install -r requirements.txt

# Install PyTorch separately (adjust for your CUDA version)
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

### Download Models

Models must be downloaded separately (~60GB total):

```python
from huggingface_hub import snapshot_download

# Base model
snapshot_download("mistralai/Mistral-7B-Instruct-v0.1", 
                  local_dir="./models/mistralai_Mistral-7B-Instruct-v0.1")

# Medical models
snapshot_download("BioMistral/BioMistral-7B",
                  local_dir="./models/BioMistral_BioMistral-7B")

snapshot_download("TachyHealthResearch/Mistral-7B-Instruct-v0.1-Medical-Finetune",
                  local_dir="./models/TachyHealthResearch_Mistral-7B-Instruct-v0.1-Medical-Finetune")
```

## 💻 Usage

### 1. Generate Merge Configurations

```bash
PYTHONPATH=src python scripts/create_yaml.py \
  --yaml-dir ./configs \
  --base "./models/mistralai_Mistral-7B-Instruct-v0.1" \
  --a "./models/BioMistral_BioMistral-7B" \
  --b "./models/TachyHealthResearch_Mistral-7B-Instruct-v0.1-Medical-Finetune" \
  --dtype bfloat16
```

### 2. Run Baseline Merges (Linear, SLERP, Task Arithmetic, DARE-TIES)

```bash
bash scripts/run_merges.sh ./configs ./merged_models
```

Or manually:
```bash
mergekit-yaml configs/linear.yaml ./merged_models/merged_Linear \
  --copy-tokenizer --cuda --allow-crimes --out-shard-size 5B
```

### 3. Run Hierarchical Merge (Our Method)

```python
from medmerge.hierarchical_merge import hierarchical_merge_cpu_load_gpu_calc, save_model
import torch

# Load and merge models
merged_model = hierarchical_merge_cpu_load_gpu_calc(
    base_model_path="./models/mistralai_Mistral-7B-Instruct-v0.1",
    model_a_path="./models/BioMistral_BioMistral-7B",
    model_b_path="./models/TachyHealthResearch_Mistral-7B-Instruct-v0.1-Medical-Finetune",
    load_dtype=torch.bfloat16,
    device="cuda:0"
)

# Save merged model
save_model(merged_model, "./merged_models/merged_Hierarchical_BF16")
```

### 4. Evaluate Models

```bash
bash scripts/run_eval.sh \
  "./merged_models/merged_Linear" \
  "Merge_Linear" \
  "./eval_results"
```

### 5. Parse Results

```bash
PYTHONPATH=src python scripts/parse_results.py \
  --eval-dir ./eval_results \
  --tasks medqa_4options,pubmedqa,mmlu_professional_medicine \
  --out summary_results.csv
```

## 🧠 Hierarchical Merge Algorithm

Our novel hierarchical merge approach:

1. **Load models to CPU** (3× 7B models, ~100GB RAM)
2. **Per-layer processing on GPU**:
   - Compute deltas: `Δ_A = θ_A - θ_base`, `Δ_B = θ_B - θ_base`
   - Adaptive weight: `w = max(0, cosine_sim(Δ_A, Δ_B))`
   - For attention projections (Q, K, V, O):
     - Reshape to attention heads
     - Compute cost matrix: `C = 1 - normalize(heads_A) @ normalize(heads_B).T`
     - Solve optimal assignment: `perm = hungarian_algorithm(C)`
     - Align heads_B according to perm
     - Interpolate: `θ_merged = lerp(θ_A, θ_B_aligned, w)`
   - For other layers:
     - Simple interpolation: `θ_merged = lerp(θ_A, θ_B, w)`
3. **Save merged model**

**Key advantages**:
- Memory-efficient (CPU storage, GPU computation)
- Attention head semantics preserved via optimal transport
- Adaptive per-layer weighting based on similarity

## 📚 Evaluation Benchmarks

- **MedQA (4-options)**: 1,273 medical exam questions
- **PubMedQA**: 500 biomedical yes/no/maybe questions  
- **MMLU Professional Medicine**: 272 medical knowledge questions

All evaluations use **5-shot prompting** and **bfloat16 precision**.

## ⚠️ Important Notes

### What's Included
✅ Complete source code for all merging methods  
✅ Evaluation and parsing scripts  
✅ Example configurations  
✅ Detailed results and analysis  

### What's NOT Included
❌ Model weights (~60GB) - download separately  
❌ Evaluation results files - run evaluations yourself  
❌ Patient data - only public benchmarks used  

### Limitations
- Requires high-end GPU (A100 or equivalent)
- Hierarchical merge needs 128GB+ RAM
- Not suitable for clinical use (research only)
- GPU non-determinism affects reproducibility

## 📖 Citation

If you use this code in your research, please cite our IEEE Smart IoT 2025 paper:

```bibtex
@inproceedings{timilsina2025hierarchical,
  title={A Novel Hierarchical Integration Method for Efficient Model Merging in Medical LLMs},
  author={Timilsina Prakrit and Nepal Anuj and Kadel Rajan and Doss Robin},
  booktitle={IEEE International Conference on Smart Internet of Things (SmartIoT)},
  year={2025},
  organization={IEEE}
}
```

**Also cite the dependencies**:
- MergeKit: https://github.com/arcee-ai/mergekit
- lm-eval-harness: https://github.com/EleutherAI/lm-evaluation-harness
- Transformers: https://github.com/huggingface/transformers

## 📜 License

MIT License - See [LICENSE](LICENSE) for details.

**Note**: Model licenses are separate and must be respected independently.

## 🙏 Acknowledgments

- **MergeKit** by Arcee AI
- **lm-eval-harness** by EleutherAI
- **Transformers** by HuggingFace
- **Mistral AI**, **BioMistral**, **TachyHealth** for base models
- IEEE Smart IoT 2025 conference organizers

## 📞 Contact

For questions about this work:
- **Prakrit Timilsina**: prakrittimilsina23@gmail.com | prakrittimilsina@thinkfortech.com
- **HuggingFace Models**: https://huggingface.co/Prakrit338
- Open an issue on GitHub for bugs/feature requests

---

**⚠️ Medical Disclaimer**: This is research code. NOT approved for clinical use, diagnosis, or treatment. Always consult qualified healthcare professionals for medical advice.
