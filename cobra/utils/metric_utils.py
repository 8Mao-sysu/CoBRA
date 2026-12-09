import torch


def compute_valid_average(src):
    valid = src[torch.isfinite(src)]
    avg = valid.mean().item() if len(valid) > 0 else float("nan")
    return avg


def compute_reward_and_gap_averages(masked_reward, cost_bks):
    valid_avg = compute_valid_average(masked_reward)
    gap = (-masked_reward - cost_bks) / cost_bks
    valid_gap = compute_valid_average(gap)
    return valid_avg, valid_gap


def get_filtered_max(reward, feasible_mask):
    """Get mean of maximum feasible rewards.
    Args:
        reward: tensor containing rewards
        feasible_mask: boolean mask for feasible solutions
    Returns:
        float: mean of maximum feasible rewards, or -inf if no feasible solutions
    """
    masked_reward = reward.masked_fill(~feasible_mask, float("-inf"))
    for dim in range(masked_reward.dim() - 1, 0, -1):
        masked_reward = masked_reward.max(dim=dim)[0]
    filtered = masked_reward[masked_reward > float("-inf")]
    return torch.tensor(float("-inf"), device=reward.device) if len(filtered) == 0 else filtered.mean()


