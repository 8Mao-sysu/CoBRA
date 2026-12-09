import torch
from torch import Tensor
import torch.nn.functional as F
from tensordict import TensorDict
from rl4co.utils.ops import gather_by_index
from rl4co.models.zoo.am.decoder import PrecomputedCache


def get_action_from_logits_and_mask(logits, mask, tan_clipping=10.0, decode_type="sampling", return_logprobs=False):
    logits = torch.tanh(logits) * tan_clipping
    logits[~mask] = float("-inf")
    logprobs = F.log_softmax(logits, dim=-1)  # [B, n+1]
    probs = logprobs.exp()
    if decode_type == "sampling":
        action = probs.multinomial(1).squeeze(-1)
    elif decode_type == "greedy":
        action = probs.argmax(-1)

    return (logprobs, action) if return_logprobs else action


def slice_cache(hidden: PrecomputedCache, step_forward_idx: Tensor) -> PrecomputedCache:
    """Slice the precomputed cache for active instances"""
    cache_slice = []
    for emb in hidden.fields:
        if isinstance(emb, Tensor) or isinstance(emb, TensorDict):
            cache_slice.append(emb[step_forward_idx])
        else:
            cache_slice.append(emb)

    return PrecomputedCache(*cache_slice)


def get_tour_length(td, actions: Tensor) -> Tensor:
    ordered_locs = torch.cat([td["locs"][:, 0:1], gather_by_index(td["locs"], actions)], dim=1)
    diff = ordered_locs - ordered_locs.roll(-1, dims=-2)
    tour_length = diff.norm(dim=-1).sum(-1)
    return tour_length
