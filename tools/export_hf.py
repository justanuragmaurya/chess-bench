"""Make a Hugging Face release folder from one of our chess models, in ashLM's own release format.

    PYTHONPATH=.:<ashLM repo> <ashLM repo>/.venv/bin/python tools/export_hf.py <weights .pt> <ashLM-base release> <model card .md> <out folder>
"""
import json, shutil, sys
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file

weights, base, card, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
state = torch.load(weights, map_location="cpu", mmap=True, weights_only=True)
ref = load_file(base / "model.safetensors")
assert set(state) == set(ref), "different parameters from the base model"
for k in ref:
    assert state[k].shape == ref[k].shape and state[k].dtype == ref[k].dtype, k
    assert torch.isfinite(state[k]).all(), f"{k} has broken numbers"
out.mkdir(parents=True, exist_ok=True)
save_file({k: v.contiguous().clone() for k, v in state.items()}, out / "model.safetensors", metadata={"format": "pt"})
config = json.loads((base / "config.json").read_text())
config.update(stage="chess", step=None, source={"base_model": "justanurag/ashLM-base", "weights": Path(weights).stem})
(out / "config.json").write_text(json.dumps(config, indent=2))
shutil.copyfile(base / "tokenizer.tiktoken", out / "tokenizer.tiktoken")
shutil.copyfile(card, out / "README.md")
print("wrote", out, "- parameters changed from the base:", sum(not torch.equal(state[k], ref[k]) for k in ref), "of", len(ref))
