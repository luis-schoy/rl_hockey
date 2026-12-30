import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agents.base import Agent


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        input_dim = state_dim
        output_dim = action_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.Tanh()
        )

    def forward(self, s):
        return self.net(s)  # in (-1, 1), only the env wrapper scales


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        input_dim = state_dim + action_dim
        output_dim = 1  # Q-value

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=1))


# TD3: own implementation; adaptation to the Agent interface partly AI-generated (see AI declaration)
class ALP_TD3(Agent):
    def __init__(self, obs_dim: int, action_dim: int, config: dict) -> None:
        super().__init__(obs_dim, action_dim, config)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        hidden_dim = config['hidden_dim']
        lr = config['lr']
        self.gamma = config['discount']
        self.tau = config['target_update_rate']
        self.policy_delay = config['policy_delay'] # K
        self.expl_noise = config['exploration_noise'] # sigma_expl
        self.target_noise = config['target_noise'] # sigma_targ
        self.noise_clip = config['noise_clip'] # c
        self.k = 0 # counts the updates
        self.last_actor_loss = 0.0 # reported between the delayed actor updates

        self.actor = Actor(obs_dim, action_dim, hidden_dim).to(self.device)
        self.critic1 = Critic(obs_dim, action_dim, hidden_dim).to(self.device)
        self.critic2 = Critic(obs_dim, action_dim, hidden_dim).to(self.device)

        self.actor_target = copy.deepcopy(self.actor)
        self.critic1_target = copy.deepcopy(self.critic1)
        self.critic2_target = copy.deepcopy(self.critic2)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()), lr=lr
        )

    def act(self, obs: np.ndarray, deterministic: bool) -> np.ndarray:
        s = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            a = self.actor(s)
            if not deterministic:
                a = a + self.expl_noise * torch.randn_like(a)
            a = a.clamp(-1, 1)

        return a.squeeze(0).cpu().numpy()

    def update(self, batch: dict[str, np.ndarray]) -> dict[str, float]:
        self.k += 1
        s, a, r, s_next, d = (
            torch.as_tensor(batch[key], dtype=torch.float32, device=self.device)
            for key in ('s', 'a', 'r', 's2', 'd'))

        with torch.no_grad():
            noise = torch.randn_like(a) * self.target_noise
            noise = noise.clamp(-self.noise_clip, self.noise_clip)
            a_next = self.actor_target(s_next) + noise
            a_next = a_next.clamp(-1, 1)
            q1_next = self.critic1_target(s_next, a_next)
            q2_next = self.critic2_target(s_next, a_next)
            y = r + self.gamma * (1 - d) * torch.min(q1_next, q2_next)

        q1 = self.critic1(s, a)
        q2 = self.critic2(s, a)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        if self.k % self.policy_delay == 0:
            a_pred = self.actor(s)
            actor_loss = -self.critic1(s, a_pred).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
            self.last_actor_loss = actor_loss.item()

            self._soft_update(self.actor, self.actor_target)
            self._soft_update(self.critic1, self.critic1_target)
            self._soft_update(self.critic2, self.critic2_target)

        return {
            'critic_loss': critic_loss.item(),
            'q_mean': q1.mean().item(),
            'actor_loss': self.last_actor_loss
        }

    def _soft_update(self, net, target):
        with torch.no_grad():
            for p, p_target in zip(net.parameters(), target.parameters()):
                p_target.copy_(self.tau * p + (1 - self.tau) * p_target)

    def save(self, path):
        torch.save({
            "actor": self.actor.state_dict(),
            "critic1": self.critic1.state_dict(),
            "critic2": self.critic2.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic1_target": self.critic1_target.state_dict(),
            "critic2_target": self.critic2_target.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "k": self.k,
            "last_actor_loss": self.last_actor_loss,
        }, path)

    def load(self, path):
        data = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(data["actor"])
        self.critic1.load_state_dict(data["critic1"])
        self.critic2.load_state_dict(data["critic2"])
        self.actor_target.load_state_dict(data["actor_target"])
        self.critic1_target.load_state_dict(data["critic1_target"])
        self.critic2_target.load_state_dict(data["critic2_target"])
        self.actor_optimizer.load_state_dict(data["actor_optimizer"])
        self.critic_optimizer.load_state_dict(data["critic_optimizer"])
        self.k = data["k"]
        self.last_actor_loss = data["last_actor_loss"]
