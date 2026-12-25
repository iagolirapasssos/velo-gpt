"""Compares VeloGPT Big with the reference Qwen2.5 code (Hugging Face transformers).

    python tools/check-big.py tools/big-checks.json probe.json

Checks that the tokenizer gives the same token numbers, that the most likely
next token is the same, that the scores are close (the VeloGPT file has 8-bit
weights, the reference has 32-bit ones), and how many greedy tokens agree.
"""
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
checks = json.load(open(sys.argv[1], encoding="utf-8"))
velo = json.load(open(sys.argv[2], encoding="utf-8"))
tok = AutoTokenizer.from_pretrained(NAME)
lines = []
bad = 0

for text, ids in zip(checks["texts"], velo["encoded"]):
    ref = tok.encode(text, add_special_tokens=False)
    if ref != ids:
        bad += 1
        lines.append(f"- tokenizer differs on {text!r}:\n  velo {ids}\n  ref  {ref}")
lines.append(f"Tokenizer: {len(checks['texts']) - sum(1 for l in lines if 'tokenizer differs' in l)} of {len(checks['texts'])} texts identical")

model = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float32)
model.eval()
for run in velo["runs"]:
    ids = tok.encode(run["prompt"], add_special_tokens=False)
    if ids != run["ids"]:
        bad += 1
        lines.append("- prompt tokens differ")
    with torch.no_grad():
        logits = model(torch.tensor([ids])).logits[0, -1]
    ref_top = torch.topk(logits, 10).indices.tolist()
    velo_top = [t for t, _ in run["top"]]
    diffs = [abs(float(logits[t]) - s) for t, s in run["top"]]
    with torch.no_grad():
        out = model.generate(torch.tensor([ids]), max_new_tokens=len(run["greedy"]), do_sample=False)
    ref_greedy = out[0, len(ids):].tolist()
    same = 0
    for a, b in zip(ref_greedy, run["greedy"]):
        if a != b:
            break
        same += 1
    ok_top = ref_top[0] == velo_top[0]
    if not ok_top or max(diffs) > 1.5:
        bad += 1
    lines.append(
        f"Prompt {velo['runs'].index(run) + 1}: best token {'same' if ok_top else 'DIFFERENT'} "
        f"({velo_top[0]} vs {ref_top[0]}), top-10 overlap {len(set(ref_top) & set(velo_top))}/10, "
        f"largest score difference {max(diffs):.3f}, greedy tokens in agreement {same}/{len(run['greedy'])}, "
        f"prompt {run['prompt_ms'] / 1000:.1f} s for {len(ids)} tokens, {len(run['greedy']) / max(run['gen_ms'] / 1000, 1e-9):.2f} tokens/s\n"
        f"  VeloGPT: {run['text']!r}\n  reference: {tok.decode(ref_greedy)!r}"
    )

# The same 8-bit weights, turned back into numbers by transformers itself: the
# scores must match almost exactly, which checks the math of VeloGPT Big.
gguf = os.environ.get("BIG_GGUF")
if gguf:
    qmodel = AutoModelForCausalLM.from_pretrained(os.path.dirname(gguf), gguf_file=os.path.basename(gguf), torch_dtype=torch.float32)
    qmodel.eval()
    for i, run in enumerate(velo["runs"]):
        with torch.no_grad():
            logits = qmodel(torch.tensor([run["ids"]])).logits[0, -1]
        diff = max(abs(float(logits[t]) - s) for t, s in run["top"])
        if diff > 0.05:
            bad += 1
        lines.append(f"Prompt {i + 1} against the same 8-bit weights: largest score difference {diff:.5f}")

report = "\n".join(lines)
print(report)
summary = os.environ.get("GITHUB_STEP_SUMMARY")
if summary:
    with open(summary, "a", encoding="utf-8") as f:
        f.write("## VeloGPT Big against the reference\n\n```\n" + report + "\n```\n")
sys.exit(1 if bad else 0)
