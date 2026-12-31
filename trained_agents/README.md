<!-- AI-generated. This applies to the whole file. -->
# Trained agents

Trained hockey agents for the team, to use as opponents or for comparison. Every agent is a `.pt` file plus a `.json` config with the same name.

## TD3

Win / loss / draw in %, 200 games each, normal mode, no exploration noise, agent on the left side:

| Agent | Trained against | vs. weak bot | vs. strong bot |
|---|---|---|---|
| `td3_selfplay_best` | both bots, older versions and copies of itself; started from `td3_hockey_strong_best` | 98.5 / 0 / 1.5 | 93.5 / 5 / 1.5 |
| `td3_hockey_strong_best` | both bots (70 % strong, 30 % weak) in its last training stage | 90.5 / 2.5 / 7 | 89.5 / 9 / 1.5 |

Against each other, `td3_selfplay_best` won 387 of 400 games (200 on each side).

**These two agents are temporary.** They were trained without a fixed seed, so the runs cannot be reproduced. Use them as opponents, not as results for the report. New versions with fixed seeds and logs will replace them. The configs are for loading the agents, not for repeating the training.

## SAC (CrossQ)

Same test as for TD3 (win / loss / draw in %, 200 games each, agent on the left side):

| Agent | Trained against | vs. weak bot | vs. strong bot |
|---|---|---|---|
| `sac_crossq_selfplay_seed3` | both bots and older versions of itself; started from a CrossQ agent trained against the strong bot | 99.5 / 0 / 0.5 | 96.5 / 3 / 0.5 |
| `sac_crossq_selfplay_seed2` | same, other seed | 100 / 0 / 0 | 98.5 / 1.5 / 0 |

Against the TD3 agents (win / loss / draw in %, 1000 games each, 500 on each side):

| Agent | vs. `td3_selfplay_best` | vs. `td3_hockey_strong_best` |
|---|---|---|
| `sac_crossq_selfplay_seed3` | 28.5 / 70 / 1.5 | 86.4 / 11.5 / 2.1 |
| `sac_crossq_selfplay_seed2` | 17.5 / 82.3 / 0.2 | 60.8 / 37.9 / 1.3 |

Each agent trained for 1M steps against the strong bot, then 1M steps of self-play with the config next to it. The `.pt` files hold only the actor (0.3 MB instead of 103 MB): enough to play, not to continue training.

## Use an agent

From the `code/` folder:

```bash
# watch it play against the strong bot
python play.py --left ../trained_agents/td3/td3_selfplay_best.json ../trained_agents/td3/td3_selfplay_best.pt --right strong --render

# 200 games against your own agent
python play.py --left ../trained_agents/td3/td3_selfplay_best.json ../trained_agents/td3/td3_selfplay_best.pt --right <your config> <your checkpoint> --episodes 200
```

## Add your agent

Put the `.pt` file and its config in a folder for your algorithm, e.g. `trained_agents/sac/`, and add it to this file. Leave out the replay buffer (`_buffer.npz`): it can be larger than GitHub's 100 MB limit.
