# Quick Usage Guide

This is a quick reference for running the code. See [README.md](README.md) for full details.

## Prerequisites

```bash
# Install dependencies
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu118

# Download models (~60GB total)
python -c "
from huggingface_hub import snapshot_download
snapshot_download('mistralai/Mistral-7B-Instruct-v0.1', local_dir='./models/mistralai_Mistral-7B-Instruct-v0.1')
snapshot_download('BioMistral/BioMistral-7B', local_dir='./models/BioMistral_BioMistral-7B')
snapshot_download('TachyHealthResearch/Mistral-7B-Instruct-v0.1-Medical-Finetune', local_dir='./models/TachyHealthResearch_Mistral-7B-Instruct-v0.1-Medical-Finetune')
"
```

## Step 1: Generate Configs

```bash
PYTHONPATH=src python scripts/create_yaml.py \
  --yaml-dir ./configs \
  --base "./models/mistralai_Mistral-7B-Instruct-v0.1" \
  --a "./models/BioMistral_BioMistral-7B" \
  --b "./models/TachyHealthResearch_Mistral-7B-Instruct-v0.1-Medical-Finetune" \
  --dtype bfloat16
```

## Step 2: Run Merges

### Baseline Merges (Linear, SLERP, Task Arithmetic, DARE-TIES)

```bash
bash scripts/run_merges.sh ./configs ./merged_models
```

### Hierarchical Merge (Ours)

```python
from medmerge.hierarchical_merge import hierarchical_merge_cpu_load_gpu_calc, save_model
import torch

merged = hierarchical_merge_cpu_load_gpu_calc(
    base_model_path="./models/mistralai_Mistral-7B-Instruct-v0.1",
    model_a_path="./models/BioMistral_BioMistral-7B",
    model_b_path="./models/TachyHealthResearch_Mistral-7B-Instruct-v0.1-Medical-Finetune",
    load_dtype=torch.bfloat16,
    device="cuda:0"
)

save_model(merged, "./merged_models/merged_Hierarchical_BF16")
```

## Step 3: Evaluate

```bash
# Evaluate one model
bash scripts/run_eval.sh \
  "./merged_models/merged_Linear" \
  "Merge_Linear" \
  "./eval_results"

# Or loop through all models
for model_dir in ./merged_models/*/; do
    model_name=$(basename "$model_dir")
    bash scripts/run_eval.sh "$model_dir" "$model_name" "./eval_results"
done
```

## Step 4: Parse Results

```bash
PYTHONPATH=src python scripts/parse_results.py \
  --eval-dir ./eval_results \
  --tasks medqa_4options,pubmedqa,mmlu_professional_medicine \
  --out summary_results.csv

# View results
cat summary_results.csv
```

## Expected Output Structure

```
medical-llm-merge/
├── models/                              # Downloaded models (~60GB)
│   ├── mistralai_Mistral-7B-Instruct-v0.1/
│   ├── BioMistral_BioMistral-7B/
│   └── TachyHealthResearch_.../
│
├── merged_models/                       # Merged models (~70GB)
│   ├── merged_Linear/
│   ├── merged_SLERP/
│   ├── merged_TaskArith/
│   ├── merged_UniformDARE/
│   └── merged_Hierarchical_BF16/
│
└── eval_results/                        # Evaluation results
    ├── Merge_Linear/
    │   └── results.json
    ├── Merge_TaskArith/
    │   └── results.json
    └── ...
```

## Runtime Estimates (A100 GPU)

- Model download: ~20-30 minutes
- Config generation: <1 second
- Each baseline merge: ~5 minutes
- Hierarchical merge: ~15-20 minutes
- Evaluation per model: ~35-45 minutes
- **Total for 7 models**: ~5-6 hours

## Troubleshooting

**Out of Memory (GPU)**:
- Reduce batch size: `BATCH_SIZE=8 bash scripts/run_eval.sh ...`
- Use smaller models
- Check GPU memory: `nvidia-smi`

**Out of Memory (CPU for hierarchical merge)**:
- Need 128GB+ RAM for hierarchical merge
- Use cloud instances (Google Colab Pro+, AWS p3 instances)
- Or skip hierarchical merge and use baseline methods

**Model not found**:
- Check model paths in configs
- Verify models downloaded correctly
- Check `ls -la models/`

**Permission denied**:
- Make scripts executable: `chmod +x scripts/*.sh`

**Slow downloads**:
- Use HuggingFace CLI: `huggingface-cli download MODEL_ID --local-dir PATH`
- Or download manually from HuggingFace website

## Quick Test (Minimal)

Just test the code works without running full evaluation:

```bash
# Test imports
python -c "from medmerge import hierarchical_merge; print('OK')"

# Test YAML generation
PYTHONPATH=src python scripts/create_yaml.py \
  --yaml-dir ./test_configs \
  --base "test" --a "test" --b "test"
ls test_configs/

# Test parse script (with no data)
mkdir -p empty_results
PYTHONPATH=src python scripts/parse_results.py \
  --eval-dir empty_results \
  --tasks medqa_4options \
  --out test.csv || echo "Expected error: no results found"
```

---

For detailed explanations, see [README.md](README.md) and [RESULTS.md](RESULTS.md).
