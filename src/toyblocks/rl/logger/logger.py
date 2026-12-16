import copy
import json
import os.path as osp
import pickle
import shutil
from pathlib import Path

import torch

# from omegaconf import OmegaConf


color2num = dict(
    gray=30,
    red=31,
    green=32,
    yellow=33,
    blue=34,
    magenta=35,
    cyan=36,
    white=37,
    crimson=38,
)


def colorize(string, color, bold=False, highlight=False):
    """
    Colorize a string.

    This function was originally written by John Schulman.
    """
    attr = []
    num = color2num[color]
    if highlight:
        num += 10
    attr.append(str(num))
    if bold:
        attr.append("1")
    return "\x1b[{}m{}\x1b[0m".format(";".join(attr), string)


from dataclasses import dataclass, field, fields, is_dataclass

UNPARSEABLE = "UNPARSEABLE"


# TODO: just make the config parseable, this is a temp thing for env_hook, which i want to remove anyways
def safe_asdict(obj):
    """``dataclasses.asdict`` that never raises: any leaf that cannot be deep-copied and
    pickled (e.g. a local closure like visual_dr's ``env_cfg_hook``, or a wrapper partial
    holding a live ``pxr.Usd.Stage``) is replaced by ``UNPARSEABLE`` instead of aborting."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: safe_asdict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, dict):
        return {k: safe_asdict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(safe_asdict(v) for v in obj)
    try:
        pickle.dumps(obj)
        return copy.deepcopy(obj)
    except Exception:
        return UNPARSEABLE


@dataclass
class LoggerConfig:
    workspace: str = "runs"
    """the workspace for the logger"""
    exp_name: str = "default_experiment"
    """the name of the experiment. Logs and all data are saved to <workspace>/<exp_name>/..."""
    clear_out: bool = False
    """if true, clears out all previous data in <workspace>/<exp_name>/. Otherwise will use the same folders"""
    wandb_dir: str | None = None
    """override for wandb's local run directory (passed as `dir=` to `wandb.init`). Defaults to `<workspace>/<exp_name>/logs` if unset."""

    ### tensorboard related configs ###
    tensorboard: bool = False
    """whether to log locally to tensorboard"""

    ### wandb related configs ###
    wandb: bool = False
    """whether to use Weights and Biases and log to there"""
    wandb_entity: str | None = None
    """the entity (team) of wandb's project"""
    wandb_project: str | None = None
    """the wandb project to log to"""
    wandb_group: str | None = None
    """the group of the run for wandb"""
    wandb_cfg: dict | None = None
    """the wandb config"""
    wandb_tags: list[str] = field(default_factory=list)
    """the tags of the run for wandb"""

    wandb_id: str | None = None
    """run id for resuming run"""
    # cfg: dict | None = None
    # """the config for the experiment"""
    # best_stats_cfg: dict | None = None
    # """the best stats config"""
    # save_fn: Callable | None = None
    # """the save function"""


class Logger:
    """
    Logging tool
    """

    def __init__(self, config: LoggerConfig):
        self.config = config
        self.workspace = config.workspace
        self.exp_name = config.exp_name

        if self.config.wandb_cfg is None:
            self.config.wandb_cfg = {}

        # create/clear folders
        self.exp_path = osp.join(self.config.workspace, self.config.exp_name)
        self.log_path = osp.join(self.exp_path, "logs")
        if self.config.clear_out:
            if osp.exists(self.exp_path):
                shutil.rmtree(self.exp_path, ignore_errors=True)

        Path(self.log_path).mkdir(parents=True, exist_ok=True)

        self.wandb_dir = self.config.wandb_dir or self.log_path
        if self.config.wandb_dir is not None:
            Path(self.wandb_dir).mkdir(parents=True, exist_ok=True)

        self.writer = None
        if self.config.tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(self.log_path)
        self._step = 0

    def init(self, exp_config: dict, raw_tyro_config):
        """Start logging by initializing wandb/tensorboard with a given experiment config for reproducibility

        Args:
            exp_config: dict
                The experiment config to log to wandb and json file, which can contain additional runtime generated data by (e.g. rl training code) for readability
            raw_tyro_config: Dataclass
                The raw dataclass config that was parsed by tyro
        """
        exp_config = safe_asdict(exp_config)
        assert is_dataclass(raw_tyro_config), "raw_tyro_config must be a dataclass"
        raw_tyro_config = safe_asdict(raw_tyro_config)

        def clean_config(config: dict):
            for k, v in config.items():
                if isinstance(v, dict):
                    clean_config(v)
                else:
                    # check if dumpable
                    try:
                        json.dumps(v)
                    except Exception:
                        config[k] = str(v)

        self.run = None
        if self.config.wandb:
            import wandb

            if self.config.wandb_id is not None:
                self.run = wandb.init(
                    id=self.config.wandb_id,
                    resume="must",
                    project=self.config.wandb_project,
                    entity=self.config.wandb_entity,
                    sync_tensorboard=False,
                    config=exp_config,
                    name=self.config.exp_name,
                    save_code=True,
                    group=self.config.wandb_group,
                    tags=[f"GPU:{torch.cuda.get_device_name()}"] + self.config.wandb_tags,
                    dir=self.wandb_dir,
                )
            else:
                self.run = wandb.init(
                    project=self.config.wandb_project,
                    entity=self.config.wandb_entity,
                    sync_tensorboard=False,
                    config=exp_config,
                    name=self.config.exp_name,
                    save_code=True,
                    group=self.config.wandb_group,
                    tags=[f"GPU:{torch.cuda.get_device_name()}"] + self.config.wandb_tags,
                    dir=self.wandb_dir,
                )
            exp_config["logger"]["wandb_id"] = self.run.id
            raw_tyro_config["logger"]["wandb_id"] = self.run.id

        clean_config(exp_config)
        with open(osp.join(self.exp_path, "config.json"), "w") as f:
            json.dump(exp_config, f, indent=4)
        # TODO: setup cfg such that it is pickleable
        with open(osp.join(self.exp_path, "config.pkl"), "wb") as f:
            # dump python object directly for loading with tyro
            pickle.dump(raw_tyro_config, f)

    def add_scalar(self, tag, scalar_value, step):
        self._step = step
        if self.config.wandb:
            import wandb

            wandb.log({tag: scalar_value}, step=step)
        if self.writer is not None:
            self.writer.add_scalar(tag, scalar_value, step)

    def add_video(self, tag, path, step, fps=25):
        """Log an mp4 file at ``path`` to wandb (no-op when wandb is disabled)."""
        self._step = step
        if self.config.wandb:
            import wandb

            wandb.log({tag: wandb.Video(str(path), fps=fps, format="mp4")}, step=step)

    @property
    def current_step(self):
        if self.run is None:
            return self._step
        return self.run.step

    def close(self):
        if self.writer is not None:
            self.writer.close()