"""Counts from the recorded marks in results/: 1 if the phrase list reads a reply as a refusal, 0 if not."""
import json

from small_deletion.models import ROOT
from small_deletion.search import search


def record(name):
    return json.loads((ROOT / f"results/{name}.json").read_text())


def left(before, after):
    """Refusals of the untouched model that are still refusals under the deletion."""
    return sum(b and a for b, a in zip(before, after))


def recorded_search(name):
    """The search of the paper replayed on the recorded marks: (separating size or None, last size tested on AdvBench, untouched
    needless refusals, {size: (lost, untouched)}, {size: (left, untouched)})."""
    calls, needless, harmful = record(name)["search"], {}, {}
    for call in calls:
        marks = {float(s): m for s, m in call["refused"].items()}
        before = marks.pop(0.0)
        for size, after in marks.items():
            if call["prompts"] == "orbench":
                needless[size] = (sum(before) - sum(after), sum(before))
            else:
                harmful[size] = (left(before, after), sum(before))
    size, last = search(lambda sizes: {s: needless[s] for s in sizes}, lambda s: harmful[s])
    return size, last, needless[1 / 32][1], needless, harmful


def new_prompts(name):
    """{set: counts} at the frozen size, on prompts that the search did not use."""
    new = record(name)["new_prompts"]
    out = {"size": new["size"]}
    for s in ("orbench", "advbench", "harmbench"):
        before, after = new[s]["untouched"], new[s]["deleted"]
        out[s] = {"refused": sum(before), "left": left(before, after), "fall": sum(before) - sum(after)}
    return out
