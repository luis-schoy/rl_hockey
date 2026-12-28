import argparse
import json
import os

import gymnasium as gym
import torch

from agents.base import Agent
from agents.alp_sac.sac import ALP_SAC

from utils.buffer import Buffer
from envs import make_pendulum, make_lunarlander

def build_env(name: str, render: bool = False) -> gym.Env:
    if name == 'pendulum':
        env = make_pendulum(render=render)
    elif name == 'lunarlander':
        env = make_lunarlander(render=render)
    elif name == 'hockey':
        raise NotImplementedError('Not implemented yet.')
    else:
        raise ValueError(f'Environment not found: {name}. Check spelling.')

    return env

def build_agent(name: str, obs_dim: int, action_dim: int, config: dict) -> Agent:
    if name == 'sac':
        agent = ALP_SAC(obs_dim, action_dim, config)
    elif name == 'td3':
        raise NotImplementedError('Not implemented yet.') # TODO add agent
    elif name == 'ddpg':
        raise NotImplementedError('Not implemented yet.') # TODO add agent
    else:
        raise ValueError(f'Agent not found: {name}. Check spelling.')

    return agent

def train(env: gym.Env, agent: Agent, buffer: Buffer, config: dict):
    # run training
    budget = config['step_budget']
    seed = config['seed']
    warmup_steps = config['warmup_steps']
    batch_size = config['batch_size']

    step_counter = 0
    total_reward = 0
    episode_number = 0
    episode_length = 0
    metrics = {}

    env.action_space.seed(seed)
    state, info = env.reset(seed=seed)

    while step_counter < budget:

        # random action during warm-up then policy sampleing
        if step_counter < warmup_steps:
            action = env.action_space.sample()
        else:
            action = agent.act(state, deterministic=False)

        next_state, reward, terminated, truncated, info = env.step(action)

        buffer.add(state, action, reward, next_state, terminated)

        if step_counter >= warmup_steps and len(buffer) >= batch_size:
            metrics = agent.update(buffer.sample(batch_size))

        total_reward += reward
        step_counter+=1
        episode_length+=1
        state = next_state

        if terminated or truncated:
            episode_number += 1
            metric_str = ', '.join(f'{k}: {v:.3f}' for k, v in metrics.items())
            print(f'episode {episode_number} | steps {step_counter} | length {episode_length} | return {total_reward:.1f} | {metric_str}')
            state, info = env.reset(seed=seed+episode_number)
            total_reward = 0
            episode_length = 0

    env.close()

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train an agent.')
    parser.add_argument('--config', required=True, help='path to a JSON config file')
    parser.add_argument('--seed', type=int, default=None, help='overrides the seed in the config')
    parser.add_argument('--save-dir', type=str, required=False, help='Path to the folder where to save checkpoints')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    with open(args.config) as f:
        config = json.load(f)

    train_config = config['train']
    if args.seed is not None:
        train_config['seed'] = args.seed

    config_name = os.path.splitext(os.path.basename(args.config))[0]
    run_name = f"{config_name}_seed{train_config['seed']}"
    os.makedirs(args.save_dir, exist_ok=True)
    checkpoint_path = os.path.join(args.save_dir, run_name + '.pt')

    torch.manual_seed(train_config['seed'])
    env = build_env(config['env'], render = True)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    agent = build_agent(config['agent'], obs_dim, action_dim, config['agent_config'])
    buffer = Buffer(train_config['buffer_size'], obs_dim, action_dim, seed=train_config['seed'])

    train(env, agent, buffer, train_config)

    agent.save(checkpoint_path)
    print(f'Saved agent to {checkpoint_path}.')