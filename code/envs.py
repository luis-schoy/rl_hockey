import gymnasium as gym
import numpy as np
from hockey.hockey_env import HockeyEnv, BasicOpponent, Mode

def build_env(name: str, render: bool = False) -> gym.Env:
    if name == 'pendulum':
        env = make_pendulum(render=render)
    elif name == 'lunarlander':
        env = make_lunarlander(render=render)
    elif name == 'hockey_weak':
        env = make_hockey(weak=True, render=render)
    elif name == 'hockey_strong':
            env = make_hockey(weak=False, render=render)
    else:
        raise ValueError(f'Environment not found: {name}. Check spelling.')

    return env

def make_pendulum(render: bool) -> gym.Env:
    env = gym.make("Pendulum-v1", render_mode="human" if render else None)
    box_normed = gym.spaces.Box(-1, 1)
    # normed input is (-1, 1) but Pendulum-v1 expects range (-2, 2)
    env = gym.wrappers.TransformAction(env, lambda a: 2*a, box_normed)

    return env

def make_lunarlander(render: bool) -> gym.Env:
    env = gym.make("LunarLander-v3", continuous=True, render_mode='human' if render else None)
    return env

class Hockey(gym.Wrapper):
    '''
    a single-agent view of the two-player hockey game
    the agent controls player 1, opponent_function controls player 2
    '''
    def __init__(self, env: gym.Env, opponent_function, render: bool = False):
        super().__init__(env)
        self.opponent_function = opponent_function
        self.render_game = render
        # agent has 4 actions while opponent has other 4
        self.action_space = gym.spaces.Box(-1, 1, (4,), dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if self.render_game:
            self.env.render('human')
        return obs, info

    def step(self, action):
        # opponent acts on the current state
        obs_opponent = self.env.obs_agent_two()
        action_opponent = self.opponent_function(obs_opponent)
        obs, reward, done, _, info = self.env.step(np.hstack([action, action_opponent]))
        # inner env reports the time limit as terminated: treat goal and time limit as truncated
        terminated = done and info['winner'] != 0
        truncated = done and info['winner'] == 0
        if self.render_game:
            self.env.render('human')
        return obs, reward, terminated, truncated, info

def make_hockey(weak: bool, render: bool) -> gym.Env:
    env = HockeyEnv(mode=Mode.NORMAL)
    opponent = BasicOpponent(weak=weak)
    return Hockey(env, opponent.act, render)



