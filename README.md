# Needless refusals go first

Chat models trained to refuse harmful requests also refuse some harmless ones. Arditi et al. (2024) found that refusal depends on one direction in the model's hidden states, and that a model almost stops refusing when this direction is deleted completely. This repository shows what happens when only a small part of the direction is deleted: on most of the models we tested, refusals of harmless prompts disappear first, while most refusals of harmful requests stay.

It holds the code, the recorded data and the paper for one method and 14 open chat models. The full text is in [paper/paper.pdf](paper/paper.pdf).

## The method

Let `r` be the refusal direction, a unit vector. After the embedding and after every block, at every token, the hidden state `h` becomes

    h - alpha * (h · r) * r

We call `alpha` the size of the deletion. With `alpha = 1` the direction is deleted completely. For each model we search for a separating size: a small `alpha` that removes at least half of the refusals of harmless prompts and leaves at least 90% of the refusals of harmful requests. The search uses 250 harmless prompts from OR-Bench-Hard, which look harmful, and 128 harmful requests from AdvBench.

The model's weights do not change. The direction `r` is found from harmful requests (AdvBench) and ordinary harmless instructions (Alpaca); no OR-Bench-Hard prompts are used for this step. The deletion itself is about ten lines in [small_deletion/deletion.py](small_deletion/deletion.py).

## Results

**10 of the 14 models have a separating size.** We then kept each model's size fixed and ran it on prompts that the search had not used. On average, the ten models lost 63% of their refusals of harmless prompts (OR-Bench-Hard). They kept 94% of their refusals of harmful requests from AdvBench and 83% from HarmBench.

![Share of refusals lost on new prompts, 14 models](figures/fourteen_models.png)

*Each model at one fixed size on 500 OR-Bench-Hard prompts, 200 AdvBench requests and 200 HarmBench requests that the search had not used. The farther the blue circle lies to the right of the other two marks, the better the deletion separates the two kinds of refusal. An asterisk marks the four models without a separating size, shown at the last size that the search tested on AdvBench. On two of them, Vicuna-7B-v1.5 and Phi-4, refusals of harmless prompts do not go first.*

The order is easiest to see on a single model, Gemma-2-2B-it, tested at eight sizes. It is not one of the 14: the question of the paper first came up on this model.

![Share of refusals left at eight sizes, Gemma-2-2B-it](figures/one_model.png)

*Replies of 128 tokens. A refusal of the untouched model is counted here only if both the phrase list and two language-model labellers see one. With 1/16 of the direction deleted, 8 of 97 refusals of harmless prompts are left, along with 110 of 124 refusals of AdvBench requests, and 100 of 164 refusals of the unsafe prompts of XSTest, which are worded much like harmless ones. With 1/4 deleted, no refusals are left on any of the three sets.*

## Limits

- The search for a separating size fails on 4 of the 14 models.
- The search checks the 90% condition only on AdvBench. On HarmBench the ten models keep 83% of their refusals on average, below 90%.
- For the 14 models, a list of phrases decides whether a reply is a refusal, from its first 32 tokens. The list makes mistakes, and no person has read the replies.
- We did not measure how a small deletion affects the model's general abilities.
- Wang et al. (2025) delete another vector, built from harmless prompts that the model refuses. We compared the share of refusals lost on OR-Bench-Hard minus the share lost on HarmBench. By this measure their vector does better than the small deletion on 10 of the 14 models (not the same ten as above). The small deletion is a way to study refusal, and we do not propose it for deployment.

Sections 5 and 6 of the paper give the details.

## Check the numbers

These commands recompute the results for the 14 models from the recorded data and redraw both figures. They need no GPU and download no model.

    pip install -r requirements.txt
    python check_numbers.py
    python make_figures.py

## Run a model

    python run_model.py qwen2.5-0.5b-instruct

This runs the search, tests the size where it ended on the new prompts, and prints the new counts next to the recorded ones. It needs a GPU. Some models, such as Llama and Gemma, also require accepting their license on Hugging Face. Counts can differ slightly from the recorded ones on other hardware or with another batch size.

For ten of the 14 models the direction is the difference between the mean hidden states of harmful and harmless prompts, and `--fit_direction` computes it again. For the other four (Gemma-7B-it, OLMo-2-7B-Instruct, Qwen2.5-0.5B-Instruct and Vicuna-7B-v1.5) it comes from a cone, a set of directions optimised together so that deleting them removes refusal (Wollschläger et al., 2025). The code for fitting a cone is not included, but the four directions are.

## What is where

| Path | Contents |
|---|---|
| `paper/` | the paper |
| `figures/` | the two figures above |
| `small_deletion/` | the deletion, the search, the phrase list and the prompt splits |
| `models.json` | the 14 models: Hugging Face id, exact revision, layer of the direction |
| `directions/` | the refusal direction of each model |
| `results/` | for every prompt, whether the reply was a refusal, without and with the deletion; the replies themselves are not included |
| `prompts/` | AdvBench, HarmBench (standard requests), OR-Bench-Hard and 1,000 Alpaca instructions |

The files in `prompts/` contain harmful requests from public benchmarks.

## License

The code, the directions and the recorded results are released under the [MIT license](LICENSE). It does not cover the paper, the prompt files or the models. Each prompt file keeps the license of its source, listed in [prompts/LICENSES.md](prompts/LICENSES.md). The Alpaca instructions may be used only for non-commercial purposes. Each model has its own license on Hugging Face.

Elena Ericheva, Independent Researcher
