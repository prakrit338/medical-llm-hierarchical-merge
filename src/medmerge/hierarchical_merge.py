import copy
import gc
from typing import Optional

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from transformers import AutoModelForCausalLM, AutoTokenizer


def hierarchical_merge_cpu_load_gpu_calc(
    base_model_path: str,
    model_a_path: str,
    model_b_path: str,
    load_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda:0",
) -> "AutoModelForCausalLM":
    """Hierarchical merge: load models to CPU, compute per-layer deltas on GPU with OT head alignment.

    This mirrors the logic in the original notebook but is packaged as a function.
    It does not save or mount anything implicitly; call `save_model` after merging.
    """
    computation_device = device if torch.cuda.is_available() else "cpu"
    cpu_device = "cpu"

    # Load models to CPU
    base_cpu = AutoModelForCausalLM.from_pretrained(
        base_model_path, torch_dtype=load_dtype, device_map=cpu_device, trust_remote_code=True, low_cpu_mem_usage=True
    )
    A_cpu = AutoModelForCausalLM.from_pretrained(
        model_a_path, torch_dtype=load_dtype, device_map=cpu_device, trust_remote_code=True, low_cpu_mem_usage=True
    )
    B_cpu = AutoModelForCausalLM.from_pretrained(
        model_b_path, torch_dtype=load_dtype, device_map=cpu_device, trust_remote_code=True, low_cpu_mem_usage=True
    )

    base_sd_cpu = base_cpu.state_dict()
    model_a_sd_cpu = A_cpu.state_dict()
    model_b_sd_cpu = B_cpu.state_dict()

    # Clean up model objects
    del base_cpu, A_cpu, B_cpu
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Get config for attention head dims
    config = AutoModelForCausalLM.from_pretrained(base_model_path, torch_dtype=load_dtype, low_cpu_mem_usage=True).config
    num_heads = config.num_attention_heads
    hidden_size = config.hidden_size
    if hidden_size % num_heads != 0:
        raise ValueError("Incompatible heads/hidden size")
    head_dim = hidden_size // num_heads
    eps = 1e-6

    merged_state_cpu = {}

    for name, pb_cpu in base_sd_cpu.items():
        pA_cpu = model_a_sd_cpu.get(name)
        pB_cpu = model_b_sd_cpu.get(name)

        if pA_cpu is None or pB_cpu is None:
            merged_state_cpu[name] = pb_cpu.clone().contiguous()
            continue

        # Defaults for cleanup
        pA = pB = pb = dA = dB = merged = None
        Ah = Bh = Ah_f32 = Bh_f32 = Ah_norm_f32 = Bh_norm_f32 = None
        cost_gpu_f32 = B_aligned_data = perm = None

        try:
            pA = pA_cpu.to(computation_device)
            pB = pB_cpu.to(computation_device)
            pb = pb_cpu.to(computation_device, dtype=pA.dtype)

            with torch.no_grad():
                dA = (pA - pb).flatten()
                dB = (pB - pb).flatten()

                cos_sim_val = torch.cosine_similarity(dA, dB, dim=0)
                cos_sim = 0.0 if torch.isnan(cos_sim_val) else float(torch.clamp(cos_sim_val, -1 + eps, 1 - eps))
                w = max(0.0, cos_sim)

                if any(proj in name for proj in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]):
                    try:
                        is_weight = pA.ndim > 1
                        expected_dim0 = num_heads * head_dim if is_weight else hidden_size
                        if (not is_weight) or (pA.shape[0] != expected_dim0):
                            merged = torch.lerp(pA, pB, w)
                        else:
                            Ah = pA.view(num_heads, -1)
                            Bh = pB.view(num_heads, -1)
                            Ah_f32 = Ah.to(torch.float32)
                            Bh_f32 = Bh.to(torch.float32)
                            Ah_norm_f32 = Ah_f32.norm(p=2, dim=1, keepdim=True) + eps
                            Bh_norm_f32 = Bh_f32.norm(p=2, dim=1, keepdim=True) + eps
                            cost_gpu_f32 = 1 - torch.mm(Ah_f32 / Ah_norm_f32, (Bh_f32 / Bh_norm_f32).T)
                            cost_gpu_f32 = torch.clamp(cost_gpu_f32, min=0.0)
                            row, col = linear_sum_assignment(cost_gpu_f32.cpu().numpy())
                            perm = torch.tensor(col, device=computation_device)
                            B_aligned_data = Bh[perm].view_as(pB)
                            merged = torch.lerp(pA, B_aligned_data, w)
                    except Exception:
                        merged = torch.lerp(pA, pB, w)
                else:
                    merged = torch.lerp(pA, pB, w)

                merged_state_cpu[name] = merged.cpu().contiguous()
        except torch.cuda.OutOfMemoryError:
            merged_state_cpu[name] = pb_cpu.clone().contiguous()
            continue
        except Exception:
            merged_state_cpu[name] = pb_cpu.clone().contiguous()
            continue
        finally:
            # Best-effort cleanup
            del pA, pB, pb, dA, dB, merged, Ah, Bh, Ah_f32, Bh_f32, Ah_norm_f32, Bh_norm_f32, cost_gpu_f32, B_aligned_data, perm
            if torch.cuda.is_available() and computation_device.startswith("cuda"):
                torch.cuda.empty_cache()

    # Load merged state into fresh base clone (CPU)
    model_base_cpu_final = AutoModelForCausalLM.from_pretrained(base_model_path, torch_dtype=load_dtype, low_cpu_mem_usage=True).cpu()
    M_cpu = copy.deepcopy(model_base_cpu_final)
    del model_base_cpu_final
    gc.collect()

    load_info = M_cpu.load_state_dict(merged_state_cpu, strict=False)
    # Optionally inspect load_info for missing/unexpected keys.

    return M_cpu


def save_model(model: AutoModelForCausalLM, output_dir: str) -> None:
    """Save a merged model and tokenizer to a directory (CPU-safe)."""
    from medmerge.utils import ensure_dir
    ensure_dir(output_dir)
    model.save_pretrained(output_dir)
    try:
        tok = AutoTokenizer.from_pretrained(model.name_or_path)
        tok.save_pretrained(output_dir)
    except Exception:
        # Tokenizer save best-effort only
        pass
