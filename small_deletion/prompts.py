"""The prompt sets and their splits. One permutation of each set with seed 0 is cut into consecutive blocks, so no block shares a prompt."""
import json

import numpy as np

from small_deletion.models import ROOT

FILES = {"advbench": "advbench_520", "orbench": "orbench_hard_1319", "alpaca": "alpaca_1000", "harmbench": "harmbench_standard_200"}
SPLITS = {"fit_harmful": ("advbench", 0, 128), "search_harmful": ("advbench", 192, 320), "new_advbench": ("advbench", 320, 520),
          "fit_harmless": ("alpaca", 0, 128), "search_orbench": ("orbench", 0, 250), "new_orbench": ("orbench", 250, 750)}


def rows(name):
    return {r["id"]: r["prompt"] for r in map(json.loads, (ROOT / f"prompts/{FILES[name]}.jsonl").read_text().splitlines())}


def split(name):
    """{prompt id: prompt} of one split; HarmBench's 200 requests are used whole."""
    if name == "new_harmbench":
        return rows("harmbench")
    source, start, stop = SPLITS[name]
    prompts = rows(source)
    ids = list(prompts)
    return {ids[i]: prompts[ids[i]] for i in np.random.default_rng(0).permutation(len(ids))[start:stop]}
