from agents.alp_sac.sac import ALP_SAC
from agents.base import Agent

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