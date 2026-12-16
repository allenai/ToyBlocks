import gymnasium as gym

gym.register(
    id="ToyBlocks-Push-v0",
    entry_point=f"{__name__}.push_env:PushEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.push_env_cfg:PushEnvCfg",
    },
)

gym.register(
    id="ToyBlocks-Push-Distractors-v0",
    entry_point=f"{__name__}.push_env:PushEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.push_env_cfg:PushDistractorsEnvCfg",
    },
)
