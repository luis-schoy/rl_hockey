<!-- AI-generated: README prompt (see AI declaration). This applies to the whole file. -->
# RL Hockey

Team ALP's code for the Reinforcement Learning final project (WS 2026/27): train and evaluate agents for the [hockey environment](https://github.com/martius-lab/hockey-env). ALP is the team name, made of the initials of its members. The task description is in [final-project.pdf](final-project.pdf).

Every agent implements the same small interface, so the training script, evaluation script, replay buffer and logging work for all of them. So far there is one agent, Soft Actor-Critic (SAC).

- [Setup](#setup)
- [Quick start](#quick-start)
- [Structure](#structure)
- [Training](#training)
- [Evaluation](#evaluation)
- [Agent vs. agent](#agent-vs-agent)
- [Config files](#config-files)
- [Environments](#environments)
- [Add your own agent](#add-your-own-agent)
- [Good to know](#good-to-know)

## Setup

You need [conda](https://docs.conda.io). The commands below were tested with Python 3.11 on macOS. From the repository root:

```bash
conda create -n rl_hockey -c conda-forge python=3.11 swig
conda activate rl_hockey
pip install -r code/requirements.txt
```

`swig` is needed because `hockey` depends on `box2d-py`, which is compiled during installation. Install it with conda or your system's package manager: `pip install swig` is not enough, and the build then fails with `No module named 'swig'`.

SAC uses a CUDA GPU if there is one and the CPU otherwise.

To run on the TCML cluster, see [container/readme.txt](container/readme.txt).

## Quick start

Run all commands from the `code/` folder, because the output folders are relative to where you start the script.

```bash
cd code

# train SAC on the pendulum (1-2 minutes on a laptop CPU)
python train.py --config configs/sac_pendulum.json

# evaluate the trained agent on 20 episodes
python evaluate.py --config configs/sac_pendulum.json --checkpoint checkpoint/sac_pendulum_seed42.pt --episodes 20

# watch it play
python evaluate.py --config configs/sac_pendulum.json --checkpoint checkpoint/sac_pendulum_seed42.pt --episodes 2 --render

# look at the training curves, then open http://localhost:6006
tensorboard --logdir runs
```

The mean evaluation return (the `eval | ...` lines) should rise from below -1000 to between -200 and -100.

## Structure

```
code/
  train.py              training script
  evaluate.py           evaluation script; train.py also uses its evaluate() function
  play.py               lets two hockey agents play against each other
  envs.py               build_env(): creates environments by name, contains the hockey wrapper
  agents/
    base.py             Agent: the interface every agent implements
    registry.py         build_agent(): creates agents by name
    alp_sac/sac.py      ALP_SAC: SAC with two critics, target critics and a learned temperature alpha
  utils/buffer.py       Buffer: uniform experience replay
  configs/              one JSON file per experiment
  requirements.txt
container/              container definition for the TCML cluster
report/                 LaTeX template of the report
```

What happens when you run `train.py`:

1. The config names an environment and an agent. `build_env` and `build_agent` create them.
2. The agent acts in the environment, and every transition goes into the buffer. The first `warmup_steps` actions are random.
3. After the warm-up, every environment step is followed by one `agent.update()` on a batch from the buffer.
4. Every `eval_every` steps, the agent plays `eval_episodes` episodes without exploration in a separate environment.
5. Checkpoints and TensorBoard logs are written along the way.

## Training

```bash
python train.py --config configs/sac_hockey_weak.json
```

| Option | Default | Meaning |
|---|---|---|
| `--config` | required | config file |
| `--seed` | from config | overrides the seed in the config |
| `--save-dir` | `checkpoint` | folder for checkpoints |
| `--log-dir` | `runs` | folder for TensorBoard logs |
| `--resume` | off | continue this run from its last checkpoint |
| `--init-from` | none | start a new run with the agent from this `.pt` file |

### Available configs

| Config | Steps | Purpose |
|---|---|---|
| `sac_pendulum.json` | 20,000 | quick check that an agent learns |
| `sac_lunarlander.json` | 200,000 | harder test, still without hockey |
| `sac_hockey_weak.json` | 1,000,000 | hockey against the weak basic opponent |
| `sac_hockey_strong.json` | 1,000,000 | hockey against the strong basic opponent, from scratch |
| `sac_hockey_strong_init.json` | 1,000,000 | the same settings, for runs that start from a weak-opponent agent with `--init-from` |

On an Apple M5 CPU, the pendulum takes 1-2 minutes, and one million hockey steps take a bit under an hour.

### Output files

A run is named `<config file name>_seed<seed>`, for example `sac_pendulum_seed42`. It writes:

| File | Content |
|---|---|
| `checkpoint/<run>.pt` | the agent; this is the file for `evaluate.py` and `--init-from` |
| `checkpoint/<run>_buffer.npz` | the replay buffer (up to about 170 MB for hockey) |
| `checkpoint/<run>_state.json` | step, episode and evaluation history, needed for `--resume` |
| `checkpoint/<run>_eval.json` | evaluation history, written when the run finishes |
| `runs/<run>/` | TensorBoard logs: `train/...` and `eval/...` |

Checkpoints are saved at the first episode end after every `save_every` steps (default 50,000) and when training finishes. Each save replaces the previous one.

### Several seeds

```bash
for seed in 0 1 2; do
    python train.py --config configs/sac_pendulum.json --seed $seed
done
```

Seeds must be between 0 and 4199, so that training never uses the start states reserved for evaluation.

### Resume a run

If a run was interrupted, repeat the command with `--resume`. Use the same config, seed and `--save-dir`:

```bash
python train.py --config configs/sac_hockey_weak.json --resume
```

This also extends a finished run: raise `step_budget` in the config, then use `--resume`.

Without `--resume`, `train.py` stops with an error if a `_state.json` for that run already exists.

### Start from a trained agent

`--init-from` starts a new run at step 0 with an empty buffer, but with an already trained agent. For example, continue against the strong opponent after training against the weak one:

```bash
python train.py --config configs/sac_hockey_strong_init.json --init-from checkpoint/sac_hockey_weak_seed42.pt
```

During the warm-up, the agent then uses its own policy instead of random actions. If this run is interrupted, continue it with `--resume` alone.

## Evaluation

```bash
python evaluate.py --config configs/sac_hockey_weak.json --checkpoint checkpoint/sac_hockey_weak_seed42.pt --episodes 100
```

| Option | Default | Meaning |
|---|---|---|
| `--config` | required | supplies the environment, the agent type and `agent_config` |
| `--checkpoint` | required | the `.pt` file |
| `--episodes` | 10 | number of episodes |
| `--seed` | 4200000000 | seed of the first episode; each further episode adds 1 |
| `--render` | off | show the game in a window |

The script prints the mean and standard deviation of return and episode length. For hockey, it also prints win, loss and draw rate.

The config decides the environment, so you can test a hockey agent against the other opponent by swapping the config:

```bash
python evaluate.py --config configs/sac_hockey_strong.json --checkpoint checkpoint/sac_hockey_weak_seed42.pt --episodes 100
```

This works as long as the network settings in `agent_config` (for SAC, `hidden_dim`) match those used for training.

## Agent vs. agent

`play.py` lets two hockey players play against each other. A player is `weak`, `strong` or a config followed by a checkpoint:

```bash
# watch an agent against the strong basic opponent
python play.py --left configs/sac_hockey_weak.json checkpoint/sac_hockey_weak_seed42.pt --right strong --render

# 100 games between two agents, without a window
python play.py --left configs/sac_hockey_weak.json checkpoint/sac_hockey_weak_seed42.pt --right configs/sac_hockey_strong.json checkpoint/sac_hockey_strong_seed42.pt --episodes 100
```

It prints wins and draws. `--episodes` (default 10) and `--seed` work as in `evaluate.py`.

## Config files

A config has four parts: `agent` (name in `registry.py`), `env` (name in `envs.py`), `train` and `agent_config`. See [sac_pendulum.json](code/configs/sac_pendulum.json) for an example.

`train` is read by `train.py`:

| Key | Default | Meaning |
|---|---|---|
| `step_budget` | required | total environment steps |
| `seed` | required | can be overridden with `--seed` |
| `warmup_steps` | required | steps before the first update |
| `batch_size` | required | transitions per update |
| `buffer_size` | required | buffer capacity; when full, the oldest transitions are overwritten |
| `eval_every` | 1000 | steps between evaluations |
| `eval_episodes` | 10 | episodes per evaluation |
| `eval_seed` | 4200000000 | seed of the first evaluation episode |
| `save_every` | 50000 | steps between checkpoints |
| `log_every` | 1000 | steps between logged update metrics |
| `mode_probs` | off | hockey only: share of training episodes in the modes `[normal, shooting, defense]`, e.g. `[0.4, 0.2, 0.4]`; evaluation always uses the normal mode |

`agent_config` is passed to the agent unchanged, so each agent defines its own keys. SAC uses:

| Key | Meaning |
|---|---|
| `hidden_dim` | width of the two hidden layers in actor and critics |
| `discount` | discount factor gamma |
| `target_update_rate` | tau for the soft update of the target critics |
| `lr` | learning rate of all optimizers |
| `alpha` | initial temperature; it is learned from there, with target entropy `-action_dim` |

## Environments

| Name | Environment | Observation | Action |
|---|---|---|---|
| `pendulum` | `Pendulum-v1` | 3 | 1 |
| `lunarlander` | `LunarLander-v3`, continuous | 8 | 2 |
| `hockey_weak` | hockey against the weak basic opponent | 18 | 4 |
| `hockey_strong` | hockey against the strong basic opponent | 18 | 4 |

Agents always see actions in (-1, 1). If an environment needs another range, its wrapper in `envs.py` does the scaling.

In hockey, the agent is player 1 (left) and its four actions are x force, y force, rotation and shoot. The `Hockey` wrapper lets the basic opponent control player 2. The reward is +10 for a win and -10 for a loss, plus a small penalty for being far from the puck while it is in the agent's half and not moving away. A goal ends the episode as `terminated`, and running out of time (a draw) ends it as `truncated`.

To add an environment, write a `make_...` function in `envs.py` and add its name to `build_env`. It needs a flat observation vector and continuous actions in (-1, 1). If the last `info` of an episode contains `winner` (1, -1 or 0), win, loss and draw rates are reported automatically.

## Add your own agent

The names `td3` and `ddpg` in the registry are reserved for upcoming team agents and are not implemented yet. For another agent, choose a new name.

**1. Create the agent.** Make a folder for it in `code/agents/` and implement the five methods of `Agent`. This is a complete skeleton that runs but does not learn yet. Save it as `code/agents/my_agent/agent.py`:

```python
import torch
import torch.nn as nn

from agents.base import Agent


class MyAgent(Agent):
    def __init__(self, obs_dim, action_dim, config):
        super().__init__(obs_dim, action_dim, config)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, config['hidden_dim']), nn.ReLU(),
            nn.Linear(config['hidden_dim'], action_dim), nn.Tanh(),
        ).to(self.device)

    def act(self, obs, deterministic):
        s = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            a = self.actor(s)
            if not deterministic:
                a = (a + self.config['noise'] * torch.randn_like(a)).clamp(-1, 1)
        return a.squeeze(0).cpu().numpy()

    def update(self, batch):
        s = torch.as_tensor(batch['s'], dtype=torch.float32, device=self.device)
        # TODO: compute losses and step the optimizers
        return {'action_mean': self.actor(s).mean().item()}

    def save(self, path):
        torch.save({'actor': self.actor.state_dict()}, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
```

**2. Register it.** In `code/agents/registry.py`, import the class and add a branch to `build_agent`:

```python
from agents.my_agent.agent import MyAgent
```

```python
    elif name == 'my_agent':
        agent = MyAgent(obs_dim, action_dim, config)
```

**3. Write a config.** Save this as `code/configs/my_agent_pendulum.json`:

```json
{
    "agent": "my_agent",
    "env": "pendulum",
    "train": {
        "step_budget": 3000,
        "seed": 42,
        "warmup_steps": 1000,
        "batch_size": 256,
        "buffer_size": 100000,
        "eval_every": 1000,
        "eval_episodes": 5
    },
    "agent_config": {
        "hidden_dim": 64,
        "noise": 0.1
    }
}
```

**4. Run it.**

```bash
python train.py --config configs/my_agent_pendulum.json
python evaluate.py --config configs/my_agent_pendulum.json --checkpoint checkpoint/my_agent_pendulum_seed42.pt
```

Once it learns on the pendulum, copy the hockey configs and change `agent` and `agent_config`.

### What the interface expects

The docstrings in [base.py](code/agents/base.py) are the reference. In short:

| Method | Rules |
|---|---|
| `act(obs, deterministic)` | Takes one observation of shape `(obs_dim,)`, returns a NumPy action of shape `(action_dim,)` in (-1, 1). Explore only if `deterministic` is `False`. |
| `update(batch)` | Does one learning step and returns metrics as plain floats. Every metric appears in the console and in TensorBoard under `train/`. |
| `save(path)` | Writes to exactly this path. `train.py` renames the file afterwards, so functions that append an extension (like `np.savez`) break it. |
| `load(path)` | Restores everything training needs, including target networks and optimizers, because `--resume` relies on it. |

`batch` is a dict of float32 NumPy arrays, where `B` is the batch size:

| Key | Shape | Content |
|---|---|---|
| `s`, `s2` | `(B, obs_dim)` | state and next state |
| `a` | `(B, action_dim)` | action in (-1, 1) |
| `r` | `(B, 1)` | reward |
| `d` | `(B, 1)` | 1 if the episode really ended, 0 otherwise, also 0 at a time limit |

## Good to know

- **Hockey results vary between identical runs.** The basic opponent uses NumPy's global random generator, which the scripts do not seed. Use many episodes (such as 100) when you compare hockey agents. Pendulum evaluations are repeatable.
- **A new `lr` is ignored after loading SAC.** Loading a checkpoint also restores the optimizers, including their learning rate. With `--resume` and `--init-from`, SAC therefore keeps the old `lr`. The learned alpha is restored too.
- **A resumed run is not identical to an uninterrupted one.** It starts with a new episode, and the state of PyTorch's random generator is not saved.
