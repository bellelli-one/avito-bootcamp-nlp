"""Text tower only. Match the NF4 layout used to train the supplied PEFT adapters."""

import json
from pathlib import Path

import bitsandbytes as bnb
import torch
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"


def load(folder=None, cpu_embed=False):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The submitted model requires a CUDA GPU with BF16 support")
    if folder is None:
        folder = snapshot_download(
            MODEL,
            revision=REVISION,
            allow_patterns=["*.json", "*.jinja", "merges.txt", "model*.safetensors"],
        )
    folder = Path(folder)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    config = AutoConfig.from_pretrained(folder, local_files_only=True).get_text_config()
    config.use_cache = False
    config._attn_implementation = "sdpa"
    with init_empty_weights():
        net = AutoModelForCausalLM.from_config(config)
    mapping = json.loads((folder / "model.safetensors.index.json").read_bytes())["weight_map"]
    missing = set(dict(net.named_parameters(remove_duplicate=False)))
    for shard in sorted(set(mapping.values())):
        print("Loading", shard, flush=True)
        with safe_open(folder / shard, framework="pt", device="cpu") as f:
            for src in f.keys():
                dest = src.replace("model.language_model.", "model.")
                if dest not in missing:
                    continue
                parent, field = dest.rsplit(".", 1)
                module = net.get_submodule(parent)
                tensor = f.get_tensor(src)
                if isinstance(module, nn.Linear) and parent != "lm_head" and field == "weight":
                    quant = bnb.nn.Linear4bit(
                        module.in_features,
                        module.out_features,
                        bias=False,
                        compute_dtype=torch.bfloat16,
                        quant_type="nf4",
                    )
                    quant.weight = bnb.nn.Params4bit(
                        tensor, requires_grad=False, quant_type="nf4", module=quant
                    ).to("cuda")
                    quant.bias = module.bias
                    net.set_submodule(parent, quant)
                else:
                    device = "cpu" if cpu_embed and parent == "model.embed_tokens" else "cuda"
                    param = tensor.to(device=device, dtype=torch.bfloat16)
                    if device == "cpu":
                        param = param.clone()
                    setattr(module, field, nn.Parameter(param, requires_grad=False))
                missing.remove(dest)
    if missing:
        raise RuntimeError(f"Incomplete text model: {sorted(missing)}")
    for module in net.modules():
        for key, buf in module.named_buffers(recurse=False):
            if buf.device.type == "cpu":
                setattr(module, key, buf.cuda())
    return net, tokenizer
