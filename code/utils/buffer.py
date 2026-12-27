import numpy as np

class Buffer:
    '''
    experience replay buffer class for all agents
    '''
    def __init__(self, cap: int, obs_dim: int, action_dim: int, seed: int | None = None) -> None:
        self.cap = cap
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        # prelocate storage
        self.s = np.zeros((cap, obs_dim), dtype=np.float32)
        self.a = np.zeros((cap, action_dim), dtype=np.float32)
        self.r = np.zeros((cap, 1), dtype=np.float32)
        self.s2 = np.zeros((cap, obs_dim), dtype=np.float32)
        self.d = np.zeros((cap, 1), dtype=np.float32)

        self.ptr = 0 # next row to write
        self.size = 0 # rows currently filled
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        '''
        number of transitions currently stored
        '''
        return self.size

    def add(self, s, a, r, s2, d) -> None:
        '''
        add newest experience into the buffer
        delete the oldest entry if buffer is full
        ---
        s, s2: shape (obs_dim,); a: shape (action_dim,), unscaled in (-1,1)
        r: float; d: 1 only for true terminal states, never timeouts
        '''
        i = self.ptr
        self.s[i] = s
        self.a[i] = a
        self.r[i] = r
        self.s2[i] = s2
        self.d[i] = d
        self.ptr = (self.ptr + 1) % self.cap # start at begin if cap sized reached
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch_size) -> dict:
        '''
        uniformly sample batch_size transitions (with replacement)
        ---
        returns dict with keys s, a, r, s2, d in the format of Agent.update
        '''
        idx = self.rng.integers(0, self.size, size=batch_size)
        return {
            's': self.s[idx],
            'a': self.a[idx],
            'r': self.r[idx],
            's2': self.s2[idx],
            'd': self.d[idx]
        }        
