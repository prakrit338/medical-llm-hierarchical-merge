# Experimental Results - IEEE Smart IoT 2025

**Paper**: A Novel Hierarchical Integration Method for Efficient Model Merging in Medical LLMs  
**Authors**: Prakrit Timilsina, Anuj Nepal, Rajan Kadel, Robin Doss  
**Hardware**: NVIDIA A100-SXM4-40GB (40960 MiB VRAM)  
**Precision**: bfloat16 (no quantization)  
**Evaluation**: 5-shot prompting via lm-eval-harness  
**Date**: April 2025

## Models Evaluated

1. **Base Model**: mistralai/Mistral-7B-Instruct-v0.1 (~29.49 GB)
2. **BioMistral**: BioMistral/BioMistral-7B (~14.48 GB)  
3. **TachyHealth**: TachyHealthResearch/Mistral-7B-Instruct-v0.1-Medical-Finetune (~14.48 GB)
4. **Linear Merge**: 50/50 interpolation
5. **SLERP Merge**: Spherical interpolation (t=0.5)
6. **Task Arithmetic Merge**: Task vector composition
7. **DARE-TIES Merge**: Uniform with density=0.6
8. **Hierarchical Merge**: Adaptive weighting + attention head alignment (ours)

## Main Results

### Summary Table (5-shot, bfloat16)

| Model | MedQA-4opt | MMLU Prof Med | PubMedQA | Average |
|-------|------------|---------------|----------|---------|
| **Task Arithmetic** | **45.80%** | 56.99% | **77.20%** | **59.99%** 🥇 |
| **Linear** | **45.80%** | 56.99% | 77.00% | 59.93% 🥈 |
| Base (Mistral) | 42.97% | **59.56%** | 75.80% | 59.44% 🥉 |
| **Hierarchical** | 45.01% | 54.78% | 73.40% | 57.73% |
| BioMistral | 44.93% | 54.41% | 73.60% | 57.65% |
| TachyHealth | 42.89% | 53.31% | 74.00% | 56.73% |
| DARE-TIES | 36.45% | 44.85% | 68.60% | 49.97% |

### Detailed Scores with Standard Errors

#### Base Model (Mistral-7B-Instruct-v0.1)
```
MedQA (4-options):         acc = 0.4297 ± 0.0139  |  acc_norm = 0.4297 ± 0.0139
MMLU Professional Medicine: acc = 0.5956 ± 0.0298
PubMedQA:                  acc = 0.7580 ± 0.0192
```

#### BioMistral-7B
```
MedQA (4-options):         acc = 0.4493 ± 0.0139  |  acc_norm = 0.4493 ± 0.0139
MMLU Professional Medicine: acc = 0.5441 ± 0.0303
PubMedQA:                  acc = 0.7360 ± 0.0197
```

#### TachyHealth Medical Finetune
```
MedQA (4-options):         acc = 0.4289 ± 0.0139  |  acc_norm = 0.4289 ± 0.0139
MMLU Professional Medicine: acc = 0.5331 ± 0.0303
PubMedQA:                  acc = 0.7400 ± 0.0196
```

#### Linear Merge
```
MedQA (4-options):         acc = 0.4580 ± 0.0140  |  acc_norm = 0.4580 ± 0.0140
MMLU Professional Medicine: acc = 0.5699 ± 0.0301
PubMedQA:                  acc = 0.7700 ± 0.0188
```

#### Task Arithmetic Merge
```
MedQA (4-options):         acc = 0.4580 ± 0.0140  |  acc_norm = 0.4580 ± 0.0140
MMLU Professional Medicine: acc = 0.5699 ± 0.0301
PubMedQA:                  acc = 0.7720 ± 0.0188
```

#### Uniform DARE-TIES Merge
```
MedQA (4-options):         acc = 0.3645 ± 0.0135  |  acc_norm = 0.3645 ± 0.0135
MMLU Professional Medicine: acc = 0.4485 ± 0.0302
PubMedQA:                  acc = 0.6860 ± 0.0208
```

#### Hierarchical Merge (Ours)
```
MedQA (4-options):         acc = 0.4501 ± 0.0139  |  acc_norm = 0.4501 ± 0.0139
MMLU Professional Medicine: acc = 0.5478 ± 0.0302
PubMedQA:                  acc = 0.7340 ± 0.0198
```

## Analysis

### Key Findings

1. **Simple Methods Work Best**
   - Linear and Task Arithmetic achieved highest scores (~60% average)
   - Marginal difference between them (0.06%)
   - Both outperformed individual fine-tuned models

2. **Base Model Surprisingly Strong**
   - Mistral-7B-Instruct competitive on medical tasks (59.44% average)
   - Best on MMLU Professional Medicine (59.56%)
   - Suggests strong general medical knowledge in base model

3. **Specialized Models Mixed Results**
   - BioMistral and TachyHealth didn't consistently outperform base
   - BioMistral: 44.93% on MedQA (highest among source models)
   - TachyHealth: 74.00% on PubMedQA (competitive)

4. **Hierarchical Merge Performance**
   - 57.73% average (4th place)
   - Improved over individual medical models
   - Did not outperform simpler Linear/Task Arithmetic
   - More sophisticated ≠ better performance (in this case)

5. **DARE-TIES Underperformed**
   - Significant drop (49.97% average)
   - Density=0.6 likely too aggressive
   - Need to tune density parameter (try 0.8-0.9)

### What Worked

✅ **Linear interpolation** - Simple, fast, effective  
✅ **Task Arithmetic** - Consistent improvements across tasks  
✅ **Merging strategy** - Combined knowledge from multiple sources  
✅ **Model selection** - Base + two medical specialists complementary  

### What Didn't Work as Expected

❌ **DARE-TIES** - Too much parameter dropping  
❌ **Hierarchical complexity** - Attention alignment didn't provide expected gains  
❌ **Specialized models alone** - Didn't always beat general base model  

### Implications

1. **Start Simple**: Linear or Task Arithmetic should be first choice for medical LLM merging
2. **Base Model Matters**: Strong general-purpose instruct models already have medical knowledge
3. **Hyperparameter Tuning**: DARE-TIES needs careful density tuning
4. **Complexity Trade-off**: Hierarchical merge is theoretically elegant but computationally expensive (~3x slower) without proportional gains

## Computational Details

### Runtime (A100 GPU)

| Operation | Time | Notes |
|-----------|------|-------|
| Model Loading | ~5 min | Per model, to GPU/CPU |
| Linear Merge | ~5 min | via MergeKit |
| SLERP Merge | ~5 min | via MergeKit |
| Task Arithmetic | ~5 min | via MergeKit |
| DARE-TIES | ~5 min | via MergeKit |
| **Hierarchical Merge** | **~15-20 min** | Custom implementation |
| Evaluation (per model) | ~35-45 min | 3 tasks, 5-shot, auto batch |
| **Total Pipeline** | **~5.5 hours** | 7 models + merges |

### Memory Usage

**GPU (VRAM)**:
- Model loading: ~15 GB
- Evaluation (batch=16): ~18-22 GB
- Evaluation (batch=32): ~30-35 GB
- Peak usage: ~35 GB / 40 GB available

**CPU (RAM)**:
- Hierarchical merge: ~100-120 GB (3× 7B models loaded)
- State dicts: ~45 GB each
- Peak: ~130 GB

## Reproducibility Notes

### Environment
```
GPU: NVIDIA A100-SXM4-40GB
CUDA: 12.4
Driver: 550.54.15
Python: 3.10+
PyTorch: 2.x with CUDA support
Transformers: >=4.38
```

### Seeds
```python
random_seed = 0
numpy_seed = 1234
torch_manual_seed = 1234
fewshot_seed = 1234
```

### Known Variability Sources
- GPU non-determinism (~0.1-0.5% variation)
- Auto batch sizing differences
- Library version changes

### Storage Requirements
- Base models: ~58.45 GB
- Merged models: ~72.40 GB (5 merges)
- Evaluation results: ~5-10 GB
- **Total**: ~140-150 GB

## Future Work

### Potential Improvements
1. **Tune DARE-TIES**: Test density values 0.7, 0.8, 0.9
2. **Weight Exploration**: Try non-uniform merge weights
3. **More Models**: Test 13B, 70B parameter models
4. **Domain Tasks**: Evaluate on specialized medical benchmarks
5. **Ensemble**: Combine predictions from multiple merges
6. **Instruction Tuning**: Post-merge fine-tuning on medical instructions

### Research Questions
- Why does Task Arithmetic slightly outperform Linear?
- Can hierarchical merge benefit from different similarity metrics?
- What's the optimal density for DARE-TIES in medical domain?
- How do results scale to larger models?

## Citation

If you use these results, please cite our IEEE Smart IoT 2025 paper:

```bibtex
@inproceedings{timilsina2025hierarchical,
  title={A Novel Hierarchical Integration Method for Efficient Model Merging in Medical LLMs},
  author={Timilsina, Prakrit and Nepal, Anuj and Kadel, Rajan and Doss, Robin},
  booktitle={IEEE International Conference on Smart Internet of Things (SmartIoT)},
  year={2025},
  organization={IEEE}
}
```

## Acknowledgments

Results obtained using:
- **MergeKit** (Arcee AI) for baseline merges
- **lm-eval-harness** (EleutherAI) for evaluation
- **HuggingFace Transformers** for model loading
- Google Colab Pro+ for A100 GPU access
