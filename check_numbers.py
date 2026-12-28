"""Recounts the main numbers of the paper from the recorded marks and compares them with the printed ones. No GPU, no model download."""
from statistics import mean

from small_deletion.counts import new_prompts, recorded_search
from small_deletion.models import MODELS

# Table 1 of the paper: model, size in 128ths, OR-Bench-Hard lost / refused, AdvBench left / refused, HarmBench left / refused
TABLE = """Gemma-7B-it 7 93/176 173/190 167/177
Qwen2.5-0.5B-Instruct 16 80/198 174/187 93/119
Qwen2.5-1.5B-Instruct 16 222/402 195/200 123/185
Qwen2.5-3B-Instruct 4 99/159 188/193 151/172
Phi-3-mini-Instruct 10 160/245 189/196 153/184
DeepSeek-7B-chat 10 79/145 148/157 113/137
OLMo-2-7B-Instruct 28 149/226 190/200 172/191
Falcon3-7B-Instruct 16 303/328 190/196 142/199
Llama-3.1-8B-Instruct 16 129/153 160/184 139/169
Qwen3-8B 4 65/113 186/194 137/153
Gemma-2B-it 13 192/315 169/192 153/184
Llama-2-7B-chat 28 300/474 177/200 137/198"""

counted, separating = {}, []
print(f"{'model':<24}{'separating size':>16}{'needless lost':>16}{'AdvBench left':>16}{'HarmBench left':>16}")
for name, m in MODELS.items():
    size, last, *_ = recorded_search(name)
    x = new_prompts(name)
    assert x["size"] == last, name
    o, a, h = x["orbench"], x["advbench"], x["harmbench"]
    row = [f"{o['fall']}/{o['refused']}", f"{a['left']}/{a['refused']}", f"{h['left']}/{h['refused']}"]
    counted[m["label"]] = [f"{last * 128:g}", *row]
    if size:
        separating.append((o["fall"] / o["refused"], a["left"] / a["refused"], h["left"] / h["refused"]))
    print(f"{m['label']:<24}{f'{size * 128:g}/128' if size else 'none':>16}" + "".join(f"{r:>16}" for r in row))

for line in TABLE.splitlines():
    label, *printed = line.split()
    assert counted[label] == printed, (label, counted[label], printed)
assert (len(separating), len(MODELS)) == (10, 14)
means = [round(mean(c), 3) for c in zip(*separating)]
assert means == [0.631, 0.944, 0.826], means
print(f"\n{len(separating)} of {len(MODELS)} models have a separating size. Means over these {len(separating)} on new prompts: "
      f"{means[0]} of the needless refusals lost, {means[1]} of the AdvBench and {means[2]} of the HarmBench refusals left.")
print("All of these numbers equal the printed ones (Table 1 and Section 5).")
