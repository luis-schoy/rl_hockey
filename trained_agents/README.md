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
