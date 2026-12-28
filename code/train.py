import gymnasium as gym
import torch

from agents.base import Agent
from agents.alp_sac.sac import ALP_SAC

from utils.buffer import Buffer
from envs import make_pendulum

def build_env(name: str, render: bool = False) -> gym.Env:
    if name == 'pendulum':
        env = make_pendulum(render=render)
    elif name == 'lunarlander':
        pass
    elif name == 'hockey':
        pass
    else:
        raise ValueError(f'Environment not found: {name}. Check spelling.')

    return env

def train(env: str, agent: Agent, buffer: Buffer, config: dict):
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
            print(f'episode {episode_number} | steps {step_counter} | length {episode_length} | 'f'return {total_reward:.1f} | {metric_str}')
            state, info = env.reset(seed=seed+episode_number)
            total_reward = 0
            episode_length = 0

    env.close()

if __name__ == '__main__':
    train_config = {
        'env': 'pendulum',
        'step_budget': 20_000,
        'seed': 42,
        'warmup_steps': 1_000,
        'batch_size': 256,
        'buffer_size': 1_000_000,
    }
    agent_config = {
        'hidden_dim': 256,
        'discount': 0.99,
        'target_update_rate': 0.005,
        'lr': 3e-4,
        'alpha': 0.2,
    }

    torch.manual_seed(train_config['seed'])
    env = build_env(train_config['env'])
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    agent = ALP_SAC(obs_dim, action_dim, agent_config)
    buffer = Buffer(train_config['buffer_size'], obs_dim, action_dim, seed=train_config['seed'])

    train(env, agent, buffer, train_config)