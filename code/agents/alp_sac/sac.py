from agents.base import Agent
import numpy as np
import torch.nn as nn
import torch
import torch.optim as optim
import copy


def squashed_log_prob(mu, log_sig, u):
    log_p = -0.5 * ( (u - mu) / torch.exp(log_sig))**2 - log_sig - 0.5 * np.log(2*np.pi)
    corr = 2 * (np.log(2) - u - nn.functional.softplus(-2 * u))

    out = log_p - corr

    return torch.sum(out, dim=1, keepdim=True)

class Critic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(obs_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, s, a):
        out = torch.cat((s,a), dim=1)
        return self.net(out)


class Actor(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim):
        super().__init__()

        self.body = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.mu_head = nn.Linear(hidden_dim, action_dim)
        self.log_sig_head = nn.Linear(hidden_dim, action_dim)

    def forward(self, s):
        out = self.body(s)

        mu = self.mu_head(out)
        log_sig = self.log_sig_head(out)
        log_sig = torch.clamp(log_sig, -20, 2)

        return mu, log_sig

    def sample(self, s):
        mu, log_sig = self.forward(s)
        sig = torch.exp(log_sig)

        eps = torch.randn_like(mu)

        u = mu + sig * eps

        a_tilde = torch.tanh(u)

        log_pi = squashed_log_prob(mu, log_sig, u)

        return a_tilde, log_pi



class ALP_SAC(Agent):
    def __init__(self, obs_dim: int, action_dim: int, config: dict) -> None:
        super().__init__(obs_dim, action_dim, config)

        # fetch all necesarry config details
        hidden_dim = config['hidden_dim']
        self.gamma = config['discount']
        self.tau = config['target_update_rate']
        self.lr = config['lr']
        
        # set up device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # make alpha learnable
        self.log_alpha = torch.tensor(np.log(config['alpha']), requires_grad=True, device=self.device, dtype=torch.float32)
        self.target_entropy = -action_dim

        # create actor
        self.actor = Actor(obs_dim, action_dim, hidden_dim).to(self.device)
        # create both critics
        self.a_critic = Critic(obs_dim, action_dim, hidden_dim).to(self.device)
        self.b_critic = Critic(obs_dim, action_dim, hidden_dim).to(self.device)
        # create both target critics
        self.a_target = copy.deepcopy(self.a_critic).requires_grad_(False)
        self.b_target = copy.deepcopy(self.b_critic).requires_grad_(False)
        # create optimizers
        self.actor_optim = optim.Adam(self.actor.parameters(), lr=self.lr)
        self.critic_optim = optim.Adam(
            list(self.a_critic.parameters()) + list(self.b_critic.parameters()), lr=self.lr)
        self.alpha_optim = optim.Adam([self.log_alpha], lr=self.lr)

    def soft_update(self, tau: float) -> None:
        '''
        w' <- tau * w + (1 - tau) * w'
        for both critic/target paris
        '''
        with torch.no_grad():
            for critic, target in ((self.a_critic, self.a_target), (self.b_critic, self.b_target)):
                for p, p_target in zip(critic.parameters(), target.parameters()):
                    p_target.mul_(1 - tau).add_(tau * p)



    def batch2tensor(self, batch: dict[str, np.ndarray]) -> torch.Tensor:
        s = torch.as_tensor(batch['s'], dtype=torch.float32, device=self.device)
        a = torch.as_tensor(batch['a'], dtype=torch.float32, device=self.device)
        r = torch.as_tensor(batch['r'], dtype=torch.float32, device=self.device)
        s2 = torch.as_tensor(batch['s2'], dtype=torch.float32, device=self.device)
        d = torch.as_tensor(batch['d'], dtype=torch.float32, device=self.device)

        return s, a, r, s2, d

    def compute_target(self, r, s2, d):
        with torch.no_grad():
            # sample a' and log pi(a' | s')
            a2, log_pi = self.actor.sample(s2)

            # get critic estimate
            a_q = self.a_target.forward(s2, a2)
            b_q = self.b_target.forward(s2, a2)
            # get minimum of both estimates
            q = torch.minimum(a_q, b_q)

            # compute y
            y = r + self.gamma * (1 - d) * (q - self.log_alpha.exp().detach() * log_pi)

            return y

    def update_critics(self, s, a, r, s2, d):
        y = self.compute_target(r, s2, d)

        # get current critic estimates
        a_q = self.a_critic.forward(s, a)
        b_q = self.b_critic.forward(s, a)

        # compute critic losses
        a_loss = 0.5 * nn.functional.mse_loss(a_q, y)
        b_loss = 0.5 * nn.functional.mse_loss(b_q, y)
        total_loss = a_loss + b_loss

        # optimizer step for critics
        self.critic_optim.zero_grad()
        total_loss.backward()
        self.critic_optim.step()

        return {
            'critic_a_loss': a_loss.item(),
            'critic_b_loss': b_loss.item(),
            'q_mean': a_q.mean().item()
        }

    def update_actor(self, s):
        # get fresh action
        a, log_pi = self.actor.sample(s)
        # get q values
        a_q = self.a_critic.forward(s, a)
        b_q = self.b_critic.forward(s, a)
        # get min q
        q = torch.minimum(a_q, b_q)
        # compute loss
        actor_loss = torch.mean(self.log_alpha.exp().detach() * log_pi - q)
        # optimizer step
        self.actor_optim.zero_grad()
        actor_loss.backward()
        self.actor_optim.step()

        # compute alpha loss
        alpha_loss = torch.mean(-self.log_alpha * (log_pi.detach() + self.target_entropy))
        # optimizer step
        self.alpha_optim.zero_grad()
        alpha_loss.backward()
        self.alpha_optim.step()

        return {
            'actor_loss': actor_loss.item(),
            'alpha_loss': alpha_loss.item(),
            'alpha': self.log_alpha.exp().item(),
            'entropy': -log_pi.mean().item()
        }
    
    def act(self, obs: np.ndarray, deterministic: bool) -> np.ndarray:
        # turn obs into a tensor
        s = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            if deterministic:
                # exploitation (i.e. tournament nmode)
                mu, _ = self.actor(s)
                a = torch.tanh(mu)
            else:
                # exploration (i.e. training mode)
                a, _ = self.actor.sample(s)

        # tensor back to numpy
        return a.squeeze(0).cpu().numpy()


    def update(self, batch: dict[str, np.ndarray]) -> dict[str, float]:
        # depack batch
        s, a, r, s2, d = self.batch2tensor(batch)
        # update step
        crit_dict = self.update_critics(s, a, r, s2, d)
        actor_dict = self.update_actor(s)
        self.soft_update(self.tau)

        return crit_dict | actor_dict

    def save(self, path: str) -> None:
        checkpoint = {
            'obs_dim': self.obs_dim,
            'action_dim': self.action_dim,
            'config': self.config,
            'actor': self.actor.state_dict(),
            'a_critic': self.a_critic.state_dict(),
            'b_critic': self.b_critic.state_dict(),
            'a_target': self.a_target.state_dict(),
            'b_target': self.b_target.state_dict(),
            'actor_optim': self.actor_optim.state_dict(),
            'critic_optim': self.critic_optim.state_dict(),
            'log_alpha': self.log_alpha.detach().cpu(),
            'alpha_optim': self.alpha_optim.state_dict()
        }
        torch.save(checkpoint, path)

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        if (checkpoint['obs_dim'], checkpoint['action_dim']) != (self.obs_dim, self.action_dim):
            raise ValueError(f"checkpoint dims {(checkpoint['obs_dim'], checkpoint['action_dim'])} "f"do not match agent dims {(self.obs_dim, self.action_dim)}")
        
        self.actor.load_state_dict(checkpoint['actor'])
        self.a_critic.load_state_dict(checkpoint['a_critic'])
        self.b_critic.load_state_dict(checkpoint['b_critic'])
        self.a_target.load_state_dict(checkpoint['a_target'])
        self.b_target.load_state_dict(checkpoint['b_target'])
        self.actor_optim.load_state_dict(checkpoint['actor_optim'])
        self.critic_optim.load_state_dict(checkpoint['critic_optim'])

        with torch.no_grad():
            self.log_alpha.copy_(checkpoint['log_alpha'])
        self.alpha_optim.load_state_dict(checkpoint['alpha_optim'])
        

    