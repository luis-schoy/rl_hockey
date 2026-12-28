import gymnasium as gym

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

def make_pendulum(render):
    env = gym.make("Pendulum-v1", render_mode="human" if render else None)
    box_normed = gym.spaces.Box(-1, 1)
    # normed input is (-1, 1) but Pendulum-v1 expects range (-2, 2)
    env = gym.wrappers.TransformAction(env, lambda a: 2*a, box_normed)

    return env

def make_lunarlander(render):
    env = gym.make("LunarLander-v3", continuous=True, render_mode='human' if render else None)
    return env
