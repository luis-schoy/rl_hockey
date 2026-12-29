import argparse, json, numpy as np, gymnasium as gym
from envs import build_env
from agents.registry import build_agent
from agents.base import Agent

# base seed for evaluation episodes: far above all training reset seeds
# and still bellow 2**32, the largest seed gymnasium accepts
EVAL_SEED = 4_200_000_000

def evaluate(agent: Agent, env: gym.Env, n_episodes: int, seed: int):
    returns = []
    lengths = []
    winners = [] # for tournament like environments

    for episode in range(n_episodes):
        current_state, info = env.reset(seed=seed+episode)
        ret = 0
        length = 0
        terminated, truncated = False, False

        while not (terminated or truncated):
            action = agent.act(current_state, deterministic=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            ret += reward
            length += 1
            current_state = next_state

        returns.append(ret)
        lengths.append(length)

        # hockey: info of the last step says who won (1 = agent, -1 = opponent, 0 = draw)
        if 'winner' in info:
            winners.append(info['winner'])

    results = {
        'return mean': float(np.mean(returns)),
        'return std': float(np.std(returns)),
        'length mean': float(np.mean(lengths)),
        'length std': float(np.std(lengths))
    }

    if winners:
        winners = np.array(winners)
        results['win_rate'] = float(np.mean(winners == 1))
        results['loss_rate'] = float(np.mean(winners == -1))
        results['draw_rate'] = float(np.mean(winners == 0))

    return results

# --- begin AI-generated: CLI prompt for evaluate.py (see AI declaration) ---
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Evaluate a trained agent.')
    parser.add_argument('--config', required=True, help='path to the JSON config used for training')
    parser.add_argument('--checkpoint', required=True, help='path to the saved agent (.pt)')
    parser.add_argument('--episodes', type=int, default=10, help='number of evaluation episodes')
    parser.add_argument('--seed', type=int, default=EVAL_SEED, help='base seed for the evaluation episodes')
    parser.add_argument('--render', action='store_true', help='show the environment while evaluating')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    with open(args.config) as f:
        config = json.load(f)

    env = build_env(config['env'], render=args.render)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    agent = build_agent(config['agent'], obs_dim, action_dim, config['agent_config'])
    agent.load(args.checkpoint)

    results = evaluate(agent, env, args.episodes, args.seed)
    env.close()

    for name, value in results.items():
        print(f'{name}: {value:.2f}')
# --- end AI-generated ---
