import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, os.pardir))
sys.path.append(project_root)
import time
import math
import argparse
import warnings
import logging

import torch
import pandas as pd
import numpy as np
from natsort import natsorted


from cobra.envs import get_env
import cobra.models.policy
from cobra.utils.data_utils import read_tsptw_instance, read_dumas_distance_matrix
from cobra.utils.metric_utils import get_filtered_max
from cobra.utils.utils import seed_everything


def convert_length(x):
    return x if math.isinf(x) else round(x)


logging.getLogger("rl4co").setLevel(logging.ERROR)

if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", message="Attribute.*is an instance of `nn.Module`")

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--env_name", type=str, default="tsptw")
    parser.add_argument("--policy_name", type=str, default="TSPTWPolicy", help="class name of the policy")
    parser.add_argument("--checkpoint", type=str, default="./pretrained/tsptw/tsptw50-medium.pth")
    parser.add_argument("--test_dir", type=str, default="./data/dumas")
    parser.add_argument("--save_dir", type=str, default="./results")
    parser.add_argument("--save_file", type=str, default="tsptw_dumas_results.csv")

    parser.add_argument("--max_backtrack_steps", type=int, default=5000)
    parser.add_argument("--use_cbj", action="store_true", help="Enable Conflict-Directed Backjumping")
    parser.add_argument("--cbj_slack_quantile", type=float, default=0.75, help="Attribution quantile q in [0,1]")
    args = parser.parse_args()

    csv_file = f"{args.save_dir}/{args.save_file}"
    print(f"Test data from {args.test_dir}")
    print(f"Load model from {args.checkpoint}")
    print(f"Use environment {args.env_name}")
    print(f"Max backtrack steps: {args.max_backtrack_steps}")
    print(f"Save results to {csv_file}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)

    env = get_env(
        args.env_name,
        max_backtrack_steps=args.max_backtrack_steps,
        phase="validation",
        get_reward_by_distance=True,
        use_cbj=args.use_cbj,
        cbj_slack_quantile=args.cbj_slack_quantile,
    )
    policy = getattr(cobra.models.policy, args.policy_name)()
    policy.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    policy.to(device).eval()

    os.makedirs(args.save_dir, exist_ok=True)
    test_dir = args.test_dir
    locations_dir = os.path.join(test_dir, "locations")
    distances_dir = os.path.join(test_dir, "distances")
    location_files = [f for f in natsorted(os.listdir(locations_dir)) if f.endswith(".txt")]
    instance_names = [os.path.splitext(f)[0] for f in location_files]
    if not instance_names:
        raise FileNotFoundError(f"No Dumas instances found in {locations_dir}")
    instance_names.insert(0, instance_names[0])  # Add a warm-up instance to mitigate GPU initialization time
    df_opt = pd.read_csv(os.path.join(test_dir, "Traveltime_Bounds.csv"))
    df_opt.set_index('Instance Name', inplace=True)

    scaler = 50.0
    for iteration, instance_name in enumerate(instance_names):
        opt = df_opt.loc[instance_name, 'Best Known Solution']
        location_path = os.path.join(locations_dir, f"{instance_name}.txt")
        distance_path = os.path.join(distances_dir, f"{instance_name}.txt")
        td = read_tsptw_instance(location_path)
        td["distance_matrix"] = read_dumas_distance_matrix(distance_path)
        td["duration_matrix"] = td["distance_matrix"] + td["service_time"].unsqueeze(-1)
        td = td / scaler

        start = time.time()
        out, td = env.rollout(td, policy, device=device, return_td=True)
        if iteration == 0:
            continue

        max_aug_reward = get_filtered_max(out["reward"], out["sol_feas"])
        best_cost = convert_length(-max_aug_reward.item() * scaler)
        gap = (best_cost - opt) / opt * 100
        ins_feas = out["sol_feas"].any(dim=1).float().item()

        inference_time = time.time() - start

        print(f"Instance {instance_name} finished, best cost: {best_cost} | gap: {gap: .2f}%")
        df = pd.DataFrame(
            {
                "Problem": [instance_name],
                "Length": [best_cost],
                "Gap": f"{gap:.2f}%",
                "Ins_feas": [ins_feas],
                "Solving Time": [round(inference_time, 2)],
            }
        )
        df.replace([np.inf, -np.inf], np.nan, inplace=True)

        df.to_csv(csv_file, mode="a", header=not os.path.exists(csv_file), index=False)
