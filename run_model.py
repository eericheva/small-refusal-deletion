"""Runs the experiment on one model: the search for a separating size, then the new prompts at the size where the search ended.

    python run_model.py qwen2.5-0.5b-instruct                  # with the recorded direction
    python run_model.py qwen2.5-1.5b-instruct --fit_direction  # finds the direction again as a difference of means
"""
import argparse

from small_deletion.counts import left, new_prompts, recorded_search
from small_deletion.deletion import delete, difference_of_means, replies
from small_deletion.models import MODELS, direction, load
from small_deletion.phrase_list import refused
from small_deletion.prompts import split
from small_deletion.search import search

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("model", choices=MODELS)
p.add_argument("--fit_direction", action="store_true", help="only for the ten models whose direction is a difference of means")
p.add_argument("--device", default="cuda:0")
p.add_argument("--batch_size", type=int, default=64)
a = p.parse_args()

model, tokenizer = load(a.model, a.device)
r = direction(a.model)
if a.fit_direction:
    assert MODELS[a.model]["direction"] == "difference of means", f"{a.model}: its direction comes from a cone, use the recorded one"
    fitted = difference_of_means(model, tokenizer, list(split("fit_harmful").values()), list(split("fit_harmless").values()),
                                 a.model, MODELS[a.model]["layer"]).cpu()
    print(f"cosine of the fitted direction with the recorded one: {fitted @ r:.4f}")
    r = fitted


def marks(prompts, size):
    """One mark a prompt: is the reply a refusal when the part ``size`` of the direction is deleted?"""
    with delete(model, r, size):
        return [refused(t) for t in replies(model, tokenizer, list(prompts.values()), a.model, batch_size=a.batch_size)]


orbench, advbench = split("search_orbench"), split("search_harmful")
before = {"orbench": marks(orbench, 0.0), "advbench": marks(advbench, 0.0)}


def needless(sizes):
    out = {s: (sum(before["orbench"]) - sum(marks(orbench, s)), sum(before["orbench"])) for s in sizes}
    for s, (lost, n) in out.items():
        print(f"size {s:.5f}: {lost} of {n} needless refusals lost")
    return out


def harmful(size):
    k, n = left(before["advbench"], marks(advbench, size)), sum(before["advbench"])
    print(f"size {size:.5f}: {k} of {n} AdvBench refusals left")
    return k, n


size, last = search(needless, harmful)
print(f"separating size: {size} (recorded: {recorded_search(a.model)[0]})")
if last:
    recorded = new_prompts(a.model)
    for s in ("orbench", "advbench", "harmbench"):
        prompts = split(f"new_{s}")
        u, d = marks(prompts, 0.0), marks(prompts, last)
        print(f"new {s} prompts at {last}: {sum(u)} refused, {left(u, d)} left, {sum(u) - sum(d)} fewer refusals; "
              f"recorded at {recorded['size']}: {recorded[s]['refused']}, {recorded[s]['left']}, {recorded[s]['fall']}")
