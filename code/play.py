"""
Let two hockey agents play against each other.

This whole file is AI-generated: play.py prompt (see AI declaration).
"""
import argparse
import json

import numpy as np
from hockey.hockey_env import HockeyEnv, BasicOpponent, Mode

from agents.registry import build_agent
from evaluate import EVAL_SEED

BOTS = ('weak', 'strong')


def load_player(spec: list[str], obs_dim: int, action_dim: int):
    '''
    spec: ['weak'], ['strong'] or [config path, checkpoint path]
    ---
    returns a function obs -> action that always plays without exploration
    '''
    if len(spec) == 1 and spec[0] in BOTS:
        return BasicOpponent(weak=spec[0] == 'weak').act
    if len(spec) != 2:
        raise ValueError(f"a player is 'weak', 'strong' or CONFIG CHECKPOINT, got: {' '.join(spec)}")

    config_path, checkpoint_path = spec
    with open(config_path) as f:
        config = json.load(f)
    agent = build_agent(config['agent'], obs_dim, action_dim, config['agent_config'])
    agent.load(checkpoint_path)
    return lambda obs: agent.act(obs, deterministic=True)


def play(left, right, n_episodes: int, seed: int = EVAL_SEED, render: bool = False) -> list[int]:
    '''
    let two players play against each other, the env alternates who starts with the puck
    ---
    returns the winner of every game: 1 = left, -1 = right, 0 = draw
    '''
    env = HockeyEnv(mode=Mode.NORMAL)
    winners = []

    for episode in range(n_episodes):
        obs, info = env.reset(seed=seed + episode)
        done = False
        while not done:
            if render:
                env.render('human')
            # each player sees the game from its own side
            action = np.hstack([left(obs), right(env.obs_agent_two())])
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        winners.append(int(info['winner']))
        if render:
            env.render('human')
            print(f"game {episode + 1}: {({1: 'left wins', -1: 'right wins', 0: 'draw'})[winners[-1]]}", flush=True)

    env.close()
    return winners


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Let two hockey agents play against each other.')
    player_help = "'weak', 'strong' or CONFIG CHECKPOINT"
    parser.add_argument('--left', nargs='+', required=True, metavar='PLAYER', help=player_help)
    parser.add_argument('--right', nargs='+', required=True, metavar='PLAYER', help=player_help)
    parser.add_argument('--episodes', type=int, default=10, help='number of games')
    parser.add_argument('--seed', type=int, default=EVAL_SEED, help='seed of the first game')
    parser.add_argument('--render', action='store_true', help='show the games in a window')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    np.random.seed(args.seed)  # the bots use NumPy's global random generator, already when they are created
    env = HockeyEnv(mode=Mode.NORMAL)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0] // 2  # the env action holds both players
    env.close()

    left = load_player(args.left, obs_dim, action_dim)
    right = load_player(args.right, obs_dim, action_dim)
    winners = np.array(play(left, right, args.episodes, args.seed, args.render))

    print(f"left:  {' '.join(args.left)}")
    print(f"right: {' '.join(args.right)}")
    print(f'left wins: {np.sum(winners == 1)}, right wins: {np.sum(winners == -1)}, draws: {np.sum(winners == 0)}')
