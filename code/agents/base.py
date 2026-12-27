from abc import ABC, abstractmethod
import numpy as np

class Agent(ABC):
    '''
    uniform interface every team agent uses and agreed upon norms
    - actions are always unscaled in (-1, 1); only the env wrapper scales them
    - act() takes and returns NumPy arrays
    '''

    def __init__(self, obs_dim: int, action_dim: int, config: dict) -> None:
        '''
        everything the agent uses, e.g. (target) networks, optimizers, etc.
        ---
        obs_dim, action_dim: environment facts
        config: hyperparameters used by the agent
        '''
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.config = config

    @abstractmethod
    def act(self, obs: np.ndarray, deterministic: bool) -> np.ndarray:
        '''
        chooses an action
        ---
        obs: one observation, shape (obs_dim,) 
        deterministic: explore (in training) or play (in tournament) the best action
        ---
        returns shape (action_dim,) with normed range (-1,1)
        '''
        pass

    @abstractmethod
    def update(self, batch: dict[str, np.ndarray]) -> dict[str, float]:
        '''
        one learning step on one minibatch (update various components of the agent)
        ---
        batch: the minibatch (s,a,r,s2,d) with shapes 
                (B, obs_dim)    for s/s2, 
                (B, action_dim) for a, 
                (B, 1)          for r/d
                all float32; a unscaled in (-1,1); d=1 only for true terminal states, never timeouts
                extra keys are allowed, agents ignore what they don't use
                the agent converts to tensors and moves them to its device itself
        ---
        returns metrics dict {str: float}, plain Python floats (not tensors)
        '''
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        '''
        writing checkpoints of training (e.g. network weights, optimizer states, config, dimensions, etc.)
        ---
        path: where to write to
        '''
        pass

    @abstractmethod
    def load(self, path: str) -> None:
        '''
        load checkpoint
        ---
        path: where to load from
        '''
        pass


    