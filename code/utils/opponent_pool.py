import copy

import numpy as np
import torch
import torch.nn as nn

from collections import deque

class Snapshot:
    '''
    a frozen copy of an agent's actor that plays as player 2 in hockey
    always deterministic
    '''
    def __init__(self, actor: nn.Module, snapshot_id: int, step: int) -> None:
        self.actor = copy.deepcopy(actor)
        self.actor.eval()
        self.actor.requires_grad_(False)
        self.device = next(self.actor.parameters()).device
        self.snapshot_id = snapshot_id
        self.step = step

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        s = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            mu, _ = self.actor(s)
            a = torch.tanh(mu)
        return a.squeeze(0).cpu().numpy()

    def state_dict(self) -> dict:
        # what resume needs to rebuild this snapshot
        return {'snapshot_id': self.snapshot_id, 'step': self.step, 'actor': self.actor.state_dict()}


    @classmethod
    def from_state_dict(cls, template_actor: nn.Module, state: dict) -> 'Snapshot':
        # template_actor: any actor of the same class and size (e.g. agent.actor); only its structure is used
        snapshot = cls(template_actor, state['snapshot_id'], state['step'])
        snapshot.actor.load_state_dict(state['actor'])
        return snapshot

class OpponentPool:
    '''
    opponents for self-play: fixed members (bots, teammates) and snapshots of the training agent
    one opponent per episode, sampled with PFSP
    '''
    def __init__(self, window: int = 50, k: float = 2.0, max_snapshots: int = 20, seed: int = 0) -> None:
        self.window = window
        self.k = k
        self.max_snapshots = max_snapshots
        self.rng = np.random.default_rng(seed)
        self.members = {}

    def _add(self, name: str, opponent, permanent: bool, floor: float, snapshot: Snapshot | None) -> None:
        if name in self.members:
            raise ValueError(f'opponent {name} already in the pool')
        if floor + sum(m['floor'] for m in self.members.values()) >= 1:
            raise ValueError('floors must sum to less than 1')
        self.members[name] = {'opponent': opponent, 'permanent': permanent, 'floor': floor, 'snapshot': snapshot, 'results': deque(maxlen=self.window), 'games': 0}

    def add_fixed(self, name: str, opponent, floor: float = 0.0) -> None:
        '''
        permanent member that is not a snapshot, i.e. weak and strong bot
        '''
        self._add(name, opponent, True, floor, None)

    def add_snapshot(self, snapshot: Snapshot, permanent: bool = False) -> str:
        '''
        adds a snapshot; if there are more than max_snaoshots, the olderst is removed (not counting permanent members)
        returns the member name
        '''
        name = f'snapshot_{snapshot.snapshot_id}'
        self._add(name, snapshot, permanent, 0.0, snapshot)
        evictable = [n for n, m in self.members.items() if m['snapshot'] is not None and not m['permanent']]
        if len(evictable) > self.max_snapshots:
            del self.members[evictable[0]]
        return name

    def win_rate(self, name: str) -> float:
        results = self.members[name]['results']
        return (sum(results) + 1) / (len(results) + 2)

    def probs(self) -> tuple[list[str], np.ndarray]:
        names = list(self.members)
        floors = np.array([self.members[n]['floor'] for n in names])
        weights = np.array([(1 - self.win_rate(n)) ** self.k for n in names])
        return names, floors + (1 - floors.sum()) * weights / weights.sum()

    def sample(self):
        names, probs = self.probs()
        name = names[self.rng.choice(len(names), p=probs)]
        return name, self.members[name]['opponent']

    def record(self, name: str, winner: int) -> None:
        '''
        winner: info['winner'] at episode end from player 1 view
        results for a member that was removed are dropped
        '''
        if name not in self.members:
            return
        member = self.members[name]
        member['results'].append({1: 1.0, 0: 0.5, -1: 0.0}[int(winner)])
        member['games'] += 1

    def stats(self) -> dict[str, float]:
        '''
        per-member win rate, sampling prob and total games, for logging
        '''
        names, probs = self.probs()
        out = {}
        for name, prob in zip(names, probs):
            out[f'{name}/win_rate'] = self.win_rate(name)
            out[f'{name}/prob'] = float(prob)
            out[f'{name}/games'] = self.members[name]['games']
        return out

    def state_dict(self) -> dict:
        members = []
        for name, m in self.members.items():
            members.append({'name': name, 'permanent': m['permanent'], 'floor': m['floor'],
                            'results': list(m['results']), 'games': m['games'],
                            'snapshot': m['snapshot'].state_dict() if m['snapshot'] is not None else None})
        return {'members': members, 'rng': self.rng.bit_generator.state}

    def load_state_dict(self, state: dict, template_actor: nn.Module) -> None:
        '''
        fixed members must be added again before loading, with the same names
        snapshots are rebuilt from the state
        '''
        fixed = {n: m for n, m in self.members.items() if m['snapshot'] is None}
        saved_fixed = [e['name'] for e in state['members'] if e['snapshot'] is None]
        if sorted(saved_fixed) != sorted(fixed):
            raise ValueError(f'fixed members {sorted(fixed)} do not match the saved ones {sorted(saved_fixed)}')

        self.members = {}
        for e in state['members']:
            if e['snapshot'] is None:
                member = fixed[e['name']]
            else:
                snapshot = Snapshot.from_state_dict(template_actor, e['snapshot'])
                member = {'opponent': snapshot, 'snapshot': snapshot}
            member.update(permanent=e['permanent'], floor=e['floor'], games=e['games'],
                          results=deque(e['results'], maxlen=self.window))
            self.members[e['name']] = member
        self.rng.bit_generator.state = state['rng']
        
