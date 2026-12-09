import torch
import random
import numpy as np


def infer_default_configs(problem, problem_size, hardness, seed=2025, data_dir="./data/random", checkpoint_dir="./pretrained"):
    """
    Infer parameters from problem information

    Args:
        problem: Problem type ('tspdl' or 'tsptw')
        problem_size: Problem size (50 or 100)
        hardness: Problem difficulty ('easy', 'medium', or 'hard')
        seed: Random seed for test path
        data_dir: Directory containing the test data (default: ./data/random)
        checkpoint_dir: Directory containing the pretrained models (default: ./pretrained)
    Returns:
        dict: Dictionary with inferred parameters
    """
    policy_name = f"{problem.upper()}Policy"
    checkpoint = f"{checkpoint_dir}/{problem}/{problem}{problem_size}-{hardness}.pth"
    test_path = f"{data_dir}/{problem}/test/{problem}{problem_size}_test_{hardness}_seed{seed}.npz"
    env_name = problem

    return {"policy_name": policy_name, "checkpoint": checkpoint, "test_path": test_path, "env_name": env_name}


def seed_everything(seed=2023):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)
