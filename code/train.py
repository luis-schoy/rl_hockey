import gymnasium as gym
from agents.base import Agent
from utils.buffer import Buffer
from envs import make_pendulum

def train(env: str, agent: Agent, buffer: Buffer, config: dict):
    # load env
    if env == 'pendulum':
        env = make_pendulum(render=False)
    elif env == 'lunarlander':
        pass
    elif env == 'hockey':
        pass
    else:
        raise ValueError(f'Environment not found: {env}. Check spelling.')

    # run training
    budget = config['step_budget']
    seed = config['seed']
    step_counter = 0
    total_reward = 0
    episode_number = 0
    episode_length = 0

    env.action_space.seed(seed)
    state, info = env.reset(seed=config['seed'])

    while step_counter < budget:
        action = env.action_space.sample() # TODO change later to agent.act(state, determinisitc=False)
        next_state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        step_counter+=1
        episode_length+=1
        state = next_state
        if terminated or truncated:
            episode_number += 1
            state, info = env.reset(seed=config['seed']+episode_number)
            print(f'episode {episode_number} finished: {episode_length} steps, total reward: {total_reward}, terminated: {terminated}, truncated: {truncated}')
            total_reward = 0
            episode_length = 0

    env.close()

if __name__ == '__main__':
    config = {'step_budget': 1000, 'seed': 42}
    train('pendulum', agent=None, buffer=None, config=config)