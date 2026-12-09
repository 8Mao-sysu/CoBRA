from rl4co.envs.common.base import RL4COEnvBase
from cobra.envs.tsptw.env import TSPTWBacktrackEnv
from cobra.envs.tspdl.env import TSPDLBacktrackEnv

ENV_REGISTRY = {
    "tsptw": TSPTWBacktrackEnv,
    "tspdl": TSPDLBacktrackEnv,
}


def get_env(env_name: str, generator_params={}, **kwargs) -> RL4COEnvBase:
    env_cls = ENV_REGISTRY.get(env_name, None)
    if env_cls is None:
        raise ValueError(f"Unknown environment {env_name}")
    return env_cls(generator_params=generator_params, **kwargs)