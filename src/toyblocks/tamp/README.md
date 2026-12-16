# TAMP 

<!-- TODO: maybe remove this readme or incorporate it into some documentation for how to add a new domain, predicates etc. -->

## Code Structure

`<domain>/domain.pddl`: the symbolic domain (actions and predicates) the FF planner uses
`<domain>/template`: holds the template environment files for generating new environments for data generation and evaluation for a given `<domain>`
- `<domain>/template/template_env.py`: Base environment code, necessary functions should be replaced to load the right objects in from the asset database
- `<domain>/template/template_env_cfg.py`: Base environment config code. All possible randomizations? should be included here? And let pddl env generator decide which to keep?
- `<domain>/template/codegen.py`: turns a PDDL problem into an env package from these templates
`<domain>/problems`: example problem PDDL files (task generators in `scripts/task_gen/` write more)
`<domain>/goal_predicates.py`: the goal predicates that compile to batched world-state checks (tensor implementations in `pddl_goal_tensor_conversions.py`)
`<domain>/checkpoints`: the RL flip / rotate / push / align policies vecgen runs

<!-- TODO: currently organized so that we / others can add new domains. Need to evaluate how complicated that is. Also need to evaluate
whether predicates can be shared between domains? -->

## Generate environment code from PDDL

```bash
python scripts/generate_task_from_pddl.py --headless \
    --pddl src/toyblocks/tamp/blocks/problems/pnp_stack.pddl \
    --domain_path src/toyblocks/tamp/blocks \
    --output_dir outputs \
    --num_reset_states 16

# add --visualize to open viser to view the generated instances/reset states of the tasks
# env code saved to outputs/pnp_stack/
```

To import and make the generated environment, run the following

```python
from toyblocks.cli.isaac_app import launch_app
simulation_app = launch_app()
import gymnasium as gym
import sys
sys.path.append("outputs")
import pnp_stack
from isaaclab_tasks.utils import parse_env_cfg

env_cfg = parse_env_cfg("pnp_stack-v0", num_envs=1)
env = gym.make("pnp_stack-v0", cfg=env_cfg)
```
