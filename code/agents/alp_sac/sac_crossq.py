from agents.alp_sac.sac import Actor, ALP_SAC
from agents.base import Agent
import numpy as np
import torch.nn as nn
import torch
import torch.optim as optim

class BRN(nn.Module):
    '''
    Batch Renormalization (Ioffe, 2017) as used in CrossQ
    '''
    def __init__(self, num_features: int, momentum: float = 0.99, eps: float = 1e-3, warmup_steps: int = 100_000, r_max: float = 3.0, d_max: float = 5.0) -> None:
        super().__init__()
        self.momentum = momentum
        self.eps = eps
        self.warmup_steps = warmup_steps
        self.r_max = r_max
        self.d_max = d_max

        # learned sclae and shift (gradient)
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

        # updated statistics (no grad, but saved in state_dict)
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
        self.register_buffer('steps', torch.zeros((), dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            batch_mean = x.mean(dim=0)
            batch_var = x.var(dim=0, unbiased=False)
            batch_std = torch.sqrt(batch_var + self.eps)
            x_hat = (x - batch_mean) / batch_std

            if self.steps >= self.warmup_steps:
                # renorm: pull towards running statistics
                # treat r and d as constants!
                with torch.no_grad():
                    running_std = torch.sqrt(self.running_var + self.eps)
                    r = (batch_std / running_std).clamp(1 / self.r_max, self.r_max)
                    d = ((batch_mean - self.running_mean) / running_std).clamp(-self.d_max, self.d_max)
                x_hat = x_hat * r + d

            with torch.no_grad():
                self.running_mean.mul_(self.momentum).add_((1 - self.momentum) * batch_mean)
                self.running_var.mul_(self.momentum).add_((1 - self.momentum) * batch_var)
                self.steps += 1

        else:
            x_hat = (x - self.running_mean) / torch.sqrt(self.running_var + self.eps)

        return x_hat * self.weight + self.bias

class BRNCritic(nn.Module):
    '''
    CrossQ critic: BRN on raw input, then Linear -> Relu -> BRN per hidden layer, plain linear output
    '''
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int, momentum: float = 0.99, warmup_steps: int = 100_000) -> None:
        super().__init__()
        in_dim = obs_dim + action_dim

        self.net = nn.Sequential(
            BRN(in_dim, momentum=momentum, warmup_steps=warmup_steps),
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            BRN(hidden_dim, momentum=momentum, warmup_steps=warmup_steps),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            BRN(hidden_dim, momentum=momentum, warmup_steps=warmup_steps),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, s, a):
        out = torch.cat((s, a), dim=1)
        return self.net(out)

class BRNActor(Actor):
    '''
    CrossQ actor: same as the SAC actor 
    but the body is BRN on the raw input, then Linear -> ReLU -> BRN per hidden layer
    '''
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int, momentum: float = 0.99, warmup_steps: int = 100_000) -> None:
        super().__init__(obs_dim, action_dim, hidden_dim)

        self.body = nn.Sequential(
            BRN(obs_dim, momentum=momentum, warmup_steps=warmup_steps),
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            BRN(hidden_dim, momentum=momentum, warmup_steps=warmup_steps),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            BRN(hidden_dim, momentum=momentum, warmup_steps=warmup_steps)
        )

class ALP_SAC_CROSSQ(ALP_SAC):
    '''
    CrossQ (Bhatt et al., ICLR 2024)
    SAC without target network and BRN in actor and critics
    joint forward pass of (s, a) and (s', a') through critics, delaye actor updates
    '''
    def __init__(self, obs_dim: int, action_dim: int, config: dict) -> None:
        Agent.__init__(self, obs_dim, action_dim, config)

        # fetch all necessary config details
        actor_hidden_dim = config['hidden_dim']
        critic_hidden_dim = config['critic_hidden_dim']
        self.gamma = config['discount']
        self.lr = config['lr']
        self.policy_delay = config.get('policy_delay', 3)
        betas = (config.get('adam_beta1', 0.5), 0.999)
        momentum = config.get('brn_momentum', 0.99)
        warmup_steps = config.get('brn_warmup_steps', 100_000)

        # set up device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # make alpha learnable
        self.log_alpha = torch.tensor(np.log(config['alpha']), requires_grad=True, device=self.device, dtype=torch.float32)
        self.target_entropy = -action_dim

        # create actor and both critics with BRN, NO target critics
        self.actor = BRNActor(obs_dim, action_dim, actor_hidden_dim, momentum, warmup_steps).to(self.device)
        self.a_critic = BRNCritic(obs_dim, action_dim, critic_hidden_dim, momentum, warmup_steps).to(self.device)
        self.b_critic = BRNCritic(obs_dim, action_dim, critic_hidden_dim, momentum, warmup_steps).to(self.device)

        # create optimizers (actor and critics with reduced beta1, alpha with default Adam as in the official code)
        self.actor_optim = optim.Adam(self.actor.parameters(), lr=self.lr, betas=betas)
        self.critic_optim = optim.Adam(
            list(self.a_critic.parameters()) + list(self.b_critic.parameters()), lr=self.lr, betas=betas)
        self.alpha_optim = optim.Adam([self.log_alpha], lr=self.lr)

        # count critic updates, the actor is updated every policy_delay-th one
        self.update_counter = 0

        self.actor_metrics = {}  # metrics of the last actor update, logged on every step

    def update_critics(self, s, a, r, s2, d):
        alpha = self.log_alpha.exp().detach()

        # sample a' and log pi(a' | s') with the actor in eval mode (running statistics, not updated)
        self.actor.eval()
        with torch.no_grad():
            a2, log_pi = self.actor.sample(s2)

        # joint forward pass: (s, a) and (s', a') in one batch, critics in train mode,
        # so BRN normalizes both halves with the statistics of their mixture
        self.a_critic.train()
        self.b_critic.train()
        s_all = torch.cat((s, s2), dim=0)
        a_all = torch.cat((a, a2), dim=0)
        a_q, a_q2 = torch.chunk(self.a_critic(s_all, a_all), 2, dim=0)
        b_q, b_q2 = torch.chunk(self.b_critic(s_all, a_all), 2, dim=0)

        # target from the second half, without gradient (replaces the target networks)
        q2 = torch.minimum(a_q2, b_q2).detach()
        y = r + self.gamma * (1 - d) * (q2 - alpha * log_pi)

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
        # actor in train mode
        self.actor.train()
        self.a_critic.eval()
        self.b_critic.eval()
        # the losses for actor and alpha are the same as in SAC
        return super().update_actor(s)

    def act(self, obs: np.ndarray, deterministic: bool) -> np.ndarray:
        # eval modi
        self.actor.eval()
        return super().act(obs, deterministic)

    def update(self, batch: dict[str, np.ndarray]) -> dict[str, float]:
        # depack batch
        s, a, r, s2, d = self.batch2tensor(batch)
        # critics on every step, no soft update (no target networks)
        crit_dict = self.update_critics(s, a, r, s2, d)
        self.update_counter += 1
        # actor and alpha only every policy_delay-th step
        if self.update_counter % self.policy_delay == 0:
            self.actor_metrics = self.update_actor(s)

        return crit_dict | self.actor_metrics

    def save(self, path: str) -> None:
        checkpoint = {
            'agent': 'crossq',
            'obs_dim': self.obs_dim,
            'action_dim': self.action_dim,
            'config': self.config,
            'actor': self.actor.state_dict(),
            'a_critic': self.a_critic.state_dict(),
            'b_critic': self.b_critic.state_dict(),
            'actor_optim': self.actor_optim.state_dict(),
            'critic_optim': self.critic_optim.state_dict(),
            'log_alpha': self.log_alpha.detach().cpu(),
            'alpha_optim': self.alpha_optim.state_dict(),
            'update_counter': self.update_counter
        }
        torch.save(checkpoint, path)

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        if checkpoint.get('agent') != 'crossq':
            raise ValueError(f'{path} is not a CrossQ checkpoint (e.g. a SAC checkpoint), it cannot be loaded into ALP_SAC_CROSSQ')
        if (checkpoint['obs_dim'], checkpoint['action_dim']) != (self.obs_dim, self.action_dim):
            raise ValueError(f"checkpoint dims {(checkpoint['obs_dim'], checkpoint['action_dim'])} "f"do not match agent dims {(self.obs_dim, self.action_dim)}")

        self.actor.load_state_dict(checkpoint['actor'])
        if 'a_critic' not in checkpoint:
            # actor-only file (see trained_agents/): enough to play, not to continue training
            print(f'{path} holds only the actor: the agent can play, but its critics and optimizers are untrained')
            return
        self.a_critic.load_state_dict(checkpoint['a_critic'])
        self.b_critic.load_state_dict(checkpoint['b_critic'])
        self.actor_optim.load_state_dict(checkpoint['actor_optim'])
        self.critic_optim.load_state_dict(checkpoint['critic_optim'])

        with torch.no_grad():
            self.log_alpha.copy_(checkpoint['log_alpha'])
        self.alpha_optim.load_state_dict(checkpoint['alpha_optim'])
        self.update_counter = checkpoint['update_counter']