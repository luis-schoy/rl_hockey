import argparse
import json
import os

import gymnasium as gym
import torch
from tensorboardX import SummaryWriter  # AI-generated: logging prompt (see AI declaration)

from agents.base import Agent
from agents.registry import build_agent

from utils.buffer import Buffer
from envs import build_env

from evaluate import evaluate, EVAL_SEED

# every run gets its own block of env reset seeds: run seed s uses s*SEED_BLOCK + episode_number
SEED_BLOCK = 1_000_000

def save_checkpoint(prefix: str, agent: Agent, buffer: Buffer, state: dict) -> None:
    agent.save(prefix + '.pt.tmp')
    os.replace(prefix + '.pt.tmp', prefix + '.pt')
    buffer.save(prefix + '_buffer.tmp.npz')
    os.replace(prefix + '_buffer.tmp.npz', prefix + '_buffer.npz')
    with open(prefix + '_state.json.tmp', 'w') as f:
        json.dump(state, f)
    os.replace(prefix + '_state.json.tmp', prefix + '_state.json')

def train(env: gym.Env, eval_env: gym.Env, agent: Agent, buffer: Buffer, config: dict, writer: SummaryWriter, checkpoint_prefix: str | None = None, start_state: dict | None = None) -> list:  # writer param + return hint: AI-generated: logging prompt (see AI declaration)
    # run training
    budget = config['step_budget']
    seed = config['seed']
    warmup_steps = config['warmup_steps']
    batch_size = config['batch_size']

    # continue from a saved training state if given else start at beginning
    start_state = start_state or {}
    step_counter = start_state.get('step', 0)
    total_reward = 0
    episode_number = start_state.get('episode', 0)
    episode_length = 0
    metrics = {}

    eval_every = config.get('eval_every', 1000)
    eval_episodes = config.get('eval_episodes', 10)
    eval_seed = config.get('eval_seed', EVAL_SEED)
    history = [tuple(entry) for entry in start_state.get('history', [])]
    init_from = start_state.get('init_from')  # checkpoint this run was initialized from (None = from scratch); AI-generated: init-from prompt (see AI declaration)

    save_every = config.get('save_every', 50000)
    next_save = (step_counter // save_every + 1) * save_every

    log_every = config.get('log_every', 1000)  # AI-generated: logging prompt (see AI declaration)

    if (seed + 1) * SEED_BLOCK > eval_seed:
        raise ValueError(f'seed {seed} too large: its reset seeds would overlap the eval seeds starting at {eval_seed}')

    env.action_space.seed(seed)
    state, info = env.reset(seed=seed * SEED_BLOCK + episode_number)

    while step_counter < budget:

        # random action during warm-up then policy sampleing
        # (an initialized agent already plays reasonably, so it fills the buffer with its own policy)
        if step_counter < warmup_steps and init_from is None:  # 'and init_from is None': AI-generated: init-from prompt (see AI declaration)
            action = env.action_space.sample()
        else:
            action = agent.act(state, deterministic=False)

        next_state, reward, terminated, truncated, info = env.step(action)

        buffer.add(state, action, reward, next_state, terminated)

        if step_counter >= warmup_steps and len(buffer) >= batch_size:
            metrics = agent.update(buffer.sample(batch_size))

        total_reward += reward
        step_counter+=1
        episode_length+=1
        state = next_state

        # --- begin AI-generated: logging prompt (see AI declaration) ---
        # update metrics only every log_every steps (one update per step is too much)
        if metrics and step_counter % log_every == 0:
            for key, value in metrics.items():
                writer.add_scalar(f'train/{key}', value, step_counter)
        # --- end AI-generated ---

        if step_counter % eval_every == 0:
            results = evaluate(agent, eval_env, eval_episodes, eval_seed)
            history.append((step_counter, results))
            # --- begin AI-generated: logging prompt (see AI declaration) ---
            for key, value in results.items():
                writer.add_scalar('eval/' + key.replace(' ', '_'), value, step_counter)
            # --- end AI-generated ---
            print(f"eval | steps {step_counter} | return {results['return mean']:.1f} +- {results['return std']:.1f}")

        if terminated or truncated:
            episode_number += 1
            metric_str = ', '.join(f'{k}: {v:.3f}' for k, v in metrics.items())
            # --- begin AI-generated: logging prompt (see AI declaration) ---
            writer.add_scalar('train/return', total_reward, step_counter)
            writer.add_scalar('train/length', episode_length, step_counter)
            # --- end AI-generated ---
            print(f'episode {episode_number} | steps {step_counter} | length {episode_length} | return {total_reward:.1f} | {metric_str}')
            state, info = env.reset(seed=seed * SEED_BLOCK + episode_number)
            total_reward = 0
            episode_length = 0
            # save at the first episode end after each save_every steps
            if checkpoint_prefix is not None and step_counter >= next_save:
                save_checkpoint(checkpoint_prefix, agent, buffer, {'step': step_counter, 'episode': episode_number, 'history': history, 'init_from': init_from})  # 'init_from' key: AI-generated: init-from prompt (see AI declaration)
                next_save = (step_counter // save_every + 1) * save_every

    # final save
    if checkpoint_prefix is not None:
        save_checkpoint(checkpoint_prefix, agent, buffer, {'step': step_counter, 'episode': episode_number, 'history': history, 'init_from': init_from})  # 'init_from' key: AI-generated: init-from prompt (see AI declaration)

    return history

# AI-generated: CLI prompt for train.py (see AI declaration): parse_args with --config and --seed
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train an agent.')
    parser.add_argument('--config', required=True, help='path to a JSON config file')
    parser.add_argument('--seed', type=int, default=None, help='overrides the seed in the config')
    parser.add_argument('--save-dir', type=str, required=False, default='checkpoint', help='Path to the folder where to save checkpoints')
    parser.add_argument('--log-dir', type=str, default='runs', help='parent folder for the TensorBoard logs')  # AI-generated: logging prompt (see AI declaration)
    parser.add_argument('--resume', action='store_true', help='continue the run from its last checkpoint in --save-dir')
    parser.add_argument('--init-from', type=str, default=None, help='start a new run with the agent from this .pt checkpoint (fresh buffer, step 0)')  # AI-generated: init-from prompt (see AI declaration)
    return parser.parse_args()


# AI-generated: CLI prompt for train.py (see AI declaration): base structure of __main__
# (load config, seed override, build env/agent/buffer, call train); logging parts marked separately
if __name__ == '__main__':
    args = parse_args()
    with open(args.config) as f:
        config = json.load(f)

    train_config = config['train']
    if args.seed is not None:
        train_config['seed'] = args.seed

    config_name = os.path.splitext(os.path.basename(args.config))[0]
    run_name = f"{config_name}_seed{train_config['seed']}"
    os.makedirs(args.save_dir, exist_ok=True)
    checkpoint_path = os.path.join(args.save_dir, run_name + '.pt')

    torch.manual_seed(train_config['seed'])
    env = build_env(config['env'], render = False)
    eval_env = build_env(config['env'], render = False)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    agent = build_agent(config['agent'], obs_dim, action_dim, config['agent_config'])
    buffer = Buffer(train_config['buffer_size'], obs_dim, action_dim, seed=train_config['seed'])

    # resume logic
    checkpoint_prefix = os.path.join(args.save_dir, run_name)
    state_path = checkpoint_prefix + '_state.json'
    start_state = None
    # --- begin AI-generated: init-from prompt (see AI declaration) ---
    if args.resume and args.init_from is not None:
        raise ValueError('--init-from starts a new run; to continue that run later, use --resume alone')
    # --- end AI-generated ---
    if args.resume:
        if not os.path.exists(state_path):
            raise FileNotFoundError(f'--resume given, but no checkpoint found at {state_path}')
        agent.load(checkpoint_prefix + '.pt')
        buffer.load(checkpoint_prefix + '_buffer.npz')
        with open(state_path) as f:
            start_state = json.load(f)
        print(f"Resuming {run_name} from step {start_state['step']} (episode {start_state['episode']}).")
    elif os.path.exists(state_path):
        raise FileExistsError(f'checkpoint {state_path} already exists: use --resume, another seed or --save-dir, or delete it')

    # --- begin AI-generated: init-from prompt (see AI declaration) ---
    # init from checkpoint: new run that starts with a pretrained agent (fresh buffer, step 0)
    if args.init_from is not None:
        agent.load(args.init_from)
        start_state = {'init_from': args.init_from}
        print(f'Initialized agent from {args.init_from}.')
    # --- end AI-generated ---

    purge_step = start_state['step'] + 1 if args.resume else None  # 'if args.resume': AI-generated: init-from prompt (see AI declaration)
    # --- begin AI-generated: logging prompt (see AI declaration) ---
    writer = SummaryWriter(os.path.join(args.log_dir, run_name), purge_step=purge_step)
    history = train(env, eval_env, agent, buffer, train_config, writer, checkpoint_prefix, start_state)
    writer.close()
    # --- end AI-generated ---
    env.close()
    eval_env.close()

    agent.save(checkpoint_path)
    print(f'Saved agent to {checkpoint_path}.')

    # --- begin AI-generated: logging prompt (see AI declaration) ---
    history_path = os.path.join(args.save_dir, run_name + '_eval.json')
    with open(history_path, 'w') as f:
        json.dump([{'step': step, **{k.replace(' ', '_'): v for k, v in results.items()}} for step, results in history], f, indent=2)
    print(f'Saved eval history to {history_path}.')
    # --- end AI-generated ---
