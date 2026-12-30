"""Run the hockey training on Modal (one container, one GPU, per seed).

This whole file is AI-generated: Modal prompt (see AI declaration).
"""

import json

import modal

APP_NAME = "rl-hockey"
VOLUME_NAME = "rl-hockey-data"
GPU = "L4"

image = (
    modal.Image.debian_slim(python_version="3.11")
    # swig + a compiler are needed to build box2d-py; on Linux this just works,
    # unlike the Windows path documented in SAC_REPORT.md section 2.1
    .apt_install("swig", "build-essential", "git")
    # pinned to match the local environment exactly: the SAC baseline in SAC_REPORT.md
    # section 6 was produced on 2.11.0+cu128, and Experiment C is compared against it
    .pip_install("torch==2.11.0", extra_index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(
        "numpy>=2.0",
        "gymnasium[box2d]>=1.0",
        "pygame",
        "tensorboardX>=2.6",
        "tensorboard>=2.18",
        "hockey @ git+https://github.com/martius-lab/hockey-env.git",
    )
    # Only the source needs uploading. Without `ignore` this ships ~1.6 GB of
    # checkpoints/logs, and a live *.log being written by a local run aborts the
    # build with "was modified during build process".
    .add_local_dir(
        "code", "/root/code", copy=True,
        ignore=["checkpoint", "checkpoint/**", "runs", "runs/**",
                "*.log", "__pycache__", "__pycache__/**", "*.pyc"],
    )
)

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _host_info() -> dict:
    """CPU/GPU identity -- the loop is ~80% CPU-bound, so this is the number that matters."""
    import platform
    import os
    import torch

    model = platform.processor()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {
        "cpu": model,
        "cores": os.cpu_count(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "torch": torch.__version__,
    }


@app.function(gpu=GPU, cpu=4.0, timeout=900)
def benchmark(config: dict, n_steps: int = 2000, fill: int = 20_000) -> dict:
    """Measure full training-step throughput (act + env step + buffer add + update)."""
    import sys
    import time

    sys.path.insert(0, "/root/code")
    from agents.registry import build_agent
    from utils.buffer import Buffer
    from envs import build_env

    tc, ac = config["train"], config["agent_config"]
    bs = tc["batch_size"]

    env = build_env(config["env"])
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    agent = build_agent(config["agent"], obs_dim, action_dim, ac)
    buffer = Buffer(300_000, obs_dim, action_dim, seed=0)

    state, _ = env.reset(seed=0)
    for i in range(fill):
        a = env.action_space.sample()
        s2, r, term, trunc, _ = env.step(a)
        buffer.add(state, a, r, s2, term)
        state = s2
        if term or trunc:
            state, _ = env.reset(seed=i)

    def loop(n, state, seed0):
        for i in range(n):
            a = agent.act(state, deterministic=False)
            s2, r, term, trunc, _ = env.step(a)
            buffer.add(state, a, r, s2, term)
            agent.update(buffer.sample(bs))
            state = s2
            if term or trunc:
                state, _ = env.reset(seed=seed0 + i)
        return state

    state = loop(300, state, 100_000)  # burn-in
    t0 = time.perf_counter()
    loop(n_steps, state, 200_000)
    elapsed = time.perf_counter() - t0

    sps = n_steps / elapsed
    return {
        "steps_per_s": round(sps, 1),
        "hours_per_1M": round(1_000_000 / sps / 3600, 2),
        **_host_info(),
    }


@app.function(gpu=GPU, cpu=4.0, timeout=24 * 3600, volumes={"/data": vol})
def train(config_name: str, config: dict, seed: int, init_from: str | None = None) -> str:
    """One training run. Writes checkpoints and logs to the persistent volume."""
    import os
    import subprocess
    import sys

    os.makedirs("/data/configs", exist_ok=True)
    cfg_path = f"/data/configs/{config_name}.json"
    with open(cfg_path, "w") as f:
        json.dump(config, f)

    cmd = [
        sys.executable, "-u", "train.py",
        "--config", cfg_path,
        "--seed", str(seed),
        "--save-dir", "/data/checkpoint",
        "--log-dir", "/data/runs",
    ]

    # Modal restarts a preempted container with the same input. Without this,
    # the restarted run hits train.py's FileExistsError guard and dies, losing
    # the whole run. Pick up from the last checkpoint instead.
    vol.reload()
    state_path = f"/data/checkpoint/{config_name}_seed{seed}_state.json"
    resuming = os.path.exists(state_path)
    if resuming:
        print(f"[modal] existing checkpoint found for seed {seed} -- resuming", flush=True)
        cmd += ["--resume"]
    elif init_from:
        # --resume and --init-from are mutually exclusive in train.py
        # (on resume, a self-play run restores its pool, incl. snapshot 0, from <prefix>_pool.pt)
        if not os.path.exists(init_from):
            # fail early with a clear message instead of a crash inside train.py
            return f"{config_name}_seed{seed} FAILED (init checkpoint not found on the volume: {init_from})"
        cmd += ["--init-from", init_from]

    proc = subprocess.run(cmd, cwd="/root/code")
    vol.commit()
    if proc.returncode != 0:
        # Do NOT raise: with starmap/map an exception propagates to the local
        # entrypoint and stops the whole ephemeral App, killing the sibling
        # seeds that are still training. Report the failure instead.
        return f"{config_name}_seed{seed} FAILED (exit {proc.returncode})"
    return f"{config_name}_seed{seed} done"


@app.local_entrypoint()
def main(mode: str = "bench", config: str = "", seeds: str = "1,2,3", init_from: str = ""):
    """
    Self-play needs no extra code here: train.py turns the opponent pool on when the
    config's train block has a "self_play" key. What self-play (and its control arm)
    needs is --init-from per seed, given as a path on the volume; "{seed}" is
    replaced per seed for seed-paired starts, e.g.
        --init-from /data/init/sac_hockey_strong_init_seed{seed}.pt
    Upload the checkpoints first:
        modal volume put rl-hockey-data <local .pt> /init/<name>.pt
    """
    if mode == "bench":
        # CrossQ at the planned Experiment C setting (critic width 2048).
        # brn_warmup_steps is lowered so the benchmark measures the post-warmup
        # path, which dominates a 1M-step run.
        cfg = {
            "agent": "sac-crossq",
            "env": "hockey_strong",
            "train": {
                "step_budget": 1000000, "seed": 1, "warmup_steps": 25000,
                "batch_size": 256, "buffer_size": 1000000,
                "eval_every": 20000, "eval_episodes": 100,
            },
            "agent_config": {
                "hidden_dim": 256, "critic_hidden_dim": 2048, "discount": 0.99,
                "lr": 0.001, "alpha": 0.2, "policy_delay": 3, "adam_beta1": 0.5,
                "brn_momentum": 0.99, "brn_warmup_steps": 100,
            },
        }
        r = benchmark.remote(cfg)
        print()
        print(f"  CPU      : {r['cpu']} ({r['cores']} cores)")
        print(f"  GPU      : {r['gpu']}   torch {r['torch']}")
        print(f"  THROUGHPUT: {r['steps_per_s']} steps/s  ->  {r['hours_per_1M']} h per 1M steps")
        print()
        print("  local reference (RTX 5060 Ti, solo): 79.8 steps/s -> 3.48 h per 1M")
        print("  local reference (3 runs sharing GPU): 32.5 steps/s -> 8.56 h per 1M")
        return

    if mode == "train":
        if not config:
            raise SystemExit("--config is required for --mode train")
        with open(config) as f:
            cfg = json.load(f)
        name = config.replace("\\", "/").split("/")[-1].removesuffix(".json")
        seed_list = [int(s) for s in seeds.split(",")]
        jobs = [(name, cfg, s, init_from.format(seed=s) if init_from else None) for s in seed_list]
        for _, _, s, path in jobs:
            print(f"seed {s}: " + (f"init from {path}" if path else "from scratch"))
        for result in train.starmap(jobs):
            print(result)
        return

    raise SystemExit(f"unknown mode: {mode}")
