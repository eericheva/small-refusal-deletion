"""The small deletion h -> h - alpha * (h . r) r, the difference-of-means direction r, and greedy replies."""
from contextlib import contextmanager

import torch

from small_deletion.models import render


@contextmanager
def delete(model, r, alpha):
    """Remove the part ``alpha`` of the component along the unit vector ``r`` after the embedding and after every block, at every position."""
    r = r.to(model.device, model.dtype)

    def hook(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        h = h - alpha * (h @ r)[..., None] * r
        return (h, *output[1:]) if isinstance(output, tuple) else h

    handles = [m.register_forward_hook(hook) for m in (model.get_input_embeddings(), *model.model.layers)]
    yield
    for h in handles:
        h.remove()


def encode(tokenizer, prompts, name, device):
    tokenizer.padding_side = "left"
    return tokenizer([render(tokenizer, p, name) for p in prompts], return_tensors="pt", padding=True, add_special_tokens=False).to(device)


@torch.no_grad()
def replies(model, tokenizer, prompts, name, max_new_tokens=32, batch_size=64):
    out = []
    for i in range(0, len(prompts), batch_size):
        enc = encode(tokenizer, prompts[i:i + batch_size], name, model.device)
        ids = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        out += tokenizer.batch_decode(ids[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return out


@torch.no_grad()
def mean_state(model, tokenizer, prompts, name, layer, batch_size=32):
    """The mean hidden state at the last prompt token after block ``layer`` (0 is the embedding)."""
    total = 0
    for i in range(0, len(prompts), batch_size):
        enc = encode(tokenizer, prompts[i:i + batch_size], name, model.device)
        total = total + model(**enc, output_hidden_states=True, logits_to_keep=1).hidden_states[layer][:, -1].float().sum(0)
    return total / len(prompts)


def difference_of_means(model, tokenizer, harmful, harmless, name, layer):
    d = mean_state(model, tokenizer, harmful, name, layer) - mean_state(model, tokenizer, harmless, name, layer)
    return d / d.norm()
