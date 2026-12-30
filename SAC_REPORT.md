# RL Hockey — SAC Experiments

Working notes and results, written to support the report in [report/](report/).
All numbers here are **measured on this machine**, not estimated, unless explicitly marked otherwise.

Last updated: 2026-12-30.

---

## 1. Hardware

| Component | Spec |
|---|---|
| CPU | AMD Ryzen 5 9600X — 6 physical cores / 12 threads (Zen 5) |
| GPU | NVIDIA RTX 5060 Ti (Blackwell, `sm_120`) |
| RAM | 32 GB |
| OS | Windows 11 |

Note: Windows WMI reports `AdapterRAM = 4 GB` for the GPU; this is a 32-bit overflow artifact and not the real VRAM. Irrelevant here, since the GPU is not used (see §3).

---

## 2. Environment setup (Windows)

`code/requirements.txt` **does not install cleanly on Windows**. Two failures and their fixes:

### 2.1 `box2d-py` fails to build

`pip install gymnasium[box2d]` tries to compile `box2d-py` from source via SWIG. The PyPI `swig` shim package cannot import its own module under pip's build isolation:

```
ModuleNotFoundError: No module named 'swig'
error: command 'swig.exe' failed with exit code 1
```

**Fix** — use the prebuilt conda-forge binary, skipping the compile entirely:

```bash
conda install -n rl-hockey -c conda-forge box2d-py   # installs 2.3.8
```

Then install `gymnasium` **without** the `[box2d]` extra, so pip does not try to rebuild it:

```bash
pip install "numpy>=2.0" "gymnasium>=1.0" pygame "tensorboardX>=2.6" \
            "tensorboard>=2.18" "matplotlib>=3.8" \
            "hockey @ git+https://github.com/martius-lab/hockey-env.git"
```

The `box2d` extra only exists to pull `box2d-py==2.3.5` and `pygame`; both `gymnasium` and `hockey-env` import `Box2D` directly, and 2.3.8 works fine.

### 2.2 torch must be the CUDA 12.8 build

The RTX 5060 Ti is Blackwell (`sm_120`). A plain `pip install torch` on Windows gives a CPU-only wheel, and older CUDA builds will not run on Blackwell at all.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Verify with `torch.cuda.get_arch_list()` — `sm_120` must be present.

*(In practice the runs are CPU-only anyway, see §3, but a working CUDA build is needed to benchmark the comparison and to keep the option open on other hardware.)*

### 2.3 TensorBoard

`tensorboard` is installed standalone without TensorFlow, which is correct for PyTorch/tensorboardX logging. The warning `TensorFlow installation not found - running with reduced feature set.` is expected and harmless.

Launch with an **absolute** `--logdir` — a relative path silently resolves to a non-existent directory and shows an empty dashboard, which looks like a broken install:

```powershell
& "C:\Users\luiss\miniconda3\envs\rl-hockey\Scripts\tensorboard.exe" `
    --logdir c:\Users\luiss\projects\rl_hockey\code\runs
```

---

## 3. Performance: this workload is CPU-bound, not GPU-bound

**The GPU is slower than the CPU for this model.** Measured on `hockey_weak`, full training steps (act + env step + buffer add + sample + SAC update):

| Configuration | steps/s per run |
|---|---|
| Single run, CPU (6 threads) | **174** |
| Single run, GPU | 148 |
| 3 parallel, CPU (2 threads each) | **126** |
| 3 parallel, GPU | 90 |

### Why

The networks are tiny: `obs_dim=18 → 256 → 256`, `batch_size=256`. A forward pass is ~17 MFLOP. Kernel-launch overhead and host↔device synchronisation cost more than the arithmetic saves. Each `update()` performs ~7 forward passes, 3 backward+Adam steps, a 24-launch Python loop in `soft_update`, and 7 `.item()` calls (each forcing a CUDA sync on GPU).

A larger GPU would not help. This is a latency-bound workload, not a throughput-bound one.

### Parallel scaling

CPU parallelises almost perfectly; GPU does not:

- CPU: 126.4 → 125.8 steps/s going from 1 to 3 concurrent processes (**−0.5 %**)
- GPU: 148 → 90 steps/s (**−39 %**) — concurrent processes serialise on GPU context switching

CPU thread sweep, single process (`hockey_weak`):

| Threads | 1 | 2 | 4 | 6 |
|---|---|---|---|---|
| steps/s | 122 | 126 | 144 | 174 |

### Choosing a process/thread layout

For **6 runs** on `hockey_strong`, measured:

| Layout | Per run | Aggregate | Wall clock for all 6 |
|---|---|---|---|
| **6 processes × 1 thread** | 89.2 steps/s | **535 steps/s** | **3.11 h** |
| 3 processes × 2 threads | 152.7 steps/s | 458 steps/s | 3.64 h (two batches) |

Running all six at once wins by ~32 min. Aggregate throughput is the quantity to optimise, not per-run speed.

### Reproducing these benchmarks

Run training with `CUDA_VISIBLE_DEVICES=-1` to force CPU (`sac.py` hardcodes `cuda if available`) and `OMP_NUM_THREADS` to control threads per process.

**Known limitation:** the device is not configurable from the JSON config — see §8.

---

## 4. Experimental protocol

### Evaluation

`evaluate.py` runs `eval_episodes=100` episodes with `deterministic=True`, resetting with `EVAL_SEED + episode` where `EVAL_SEED = 4_200_000_000`. Every evaluation therefore runs **the same fixed 100 episodes** — a held-out test set.

`train.py:55` enforces that training reset seeds (`seed * 1_000_000 + episode`) can never collide with the eval seeds, and raises if they would. Train/test separation is guaranteed by construction.

### Reported metric

Win rate resolution is 1 percentage point (100 episodes), so consecutive evals jitter by 1–2 points without any real change. To avoid reading noise as signal:

1. Per seed: **mean over the final 5 evaluations** (= final 100k steps).
2. Across seeds: **mean ± standard deviation**.

### Stopping rule — and a bias to avoid

Runs use a **predetermined step budget**, not a performance threshold.

Stopping when the metric looks good (e.g. "train until all seeds reach 100 %") would turn the held-out eval set into a validation set and bias the reported number upward. Because the eval episodes are fixed, selecting the stopping point using that metric is selection on noise.

Early termination is only justified when a run has **demonstrably saturated** (flat for a long window at a high level), and the saturation must be reported.

### Seeds

Seeds 1, 2, 3. Three seeds is the minimum to report spread — see §5 for why this mattered.

---

## 5. Experiment A — SAC vs. `BasicOpponent(weak=True)`

Config: [code/configs/sac_hockey_weak.json](code/configs/sac_hockey_weak.json)

| Parameter | Value |
|---|---|
| `step_budget` | 1,000,000 (stopped early at ~589k, see below) |
| `warmup_steps` | 25,000 |
| `batch_size` | 256 |
| `buffer_size` | 1,000,000 |
| `eval_every` / `eval_episodes` | 20,000 / 100 |
| `hidden_dim`, `lr`, `discount`, `tau`, `alpha₀` | 256, 3e-4, 0.99, 0.005, 0.2 |

SAC with learned temperature (`target_entropy = -action_dim = -4`), twin critics, `tanh`-squashed Gaussian policy.

### Learning curve (win rate, mean across 3 seeds)

| Step | 20k | 100k | 140k | 200k | 300k | 400k | 500k |
|---|---|---|---|---|---|---|---|
| Win % | 3 | 35 | 36 | 59 | 77 | 88 | 98 |
| Draw % | 59 | 33 | 33 | 21 | 16 | 8 | 2 |

### Final result (mean of last 5 evals, 460k–540k)

| Seed | Win | Draw | Loss | Return |
|---|---|---|---|---|
| 1 | 99.4 % | 0.4 % | 0.2 % | 9.49 |
| 2 | 96.8 % | 2.0 % | 1.2 % | 8.98 |
| 3 | 94.6 % | 4.0 % | 1.4 % | 8.70 |

> **Win rate 96.9 % ± 2.4 %, return 9.06 ± 0.40** (mean ± std across 3 seeds)

### Findings worth reporting

**A false plateau between 80k and 140k.** Win rate sat at 25–37 % for ~60k steps before climbing to 88 % by 400k. A run judged at 140k would have been written off as failed. Relevant to any early-stopping heuristic.

**Seed variance is large and matters.** Seed 1 reached 99.4 %, seed 3 reached 94.6 %. Reporting seed 1 alone would have given "99.4 %" — a materially misleading single-seed claim. This is the concrete argument for multi-seed reporting.

**Draw rate is the leading indicator.** Draws fell 59 % → 0 % and tracked improvement more sharply than win rate. Early policies stall the puck; competent ones finish. Worth plotting alongside win rate.

**Negative returns were not a reward-shaping artifact.** Early returns (−26 to −2) simply reflected a losing agent; return tracks win rate almost perfectly across the whole run.

### Why stopped at ~589k instead of 1M

Performance saturated by ~500k (98 % win, 2 % draw; seed 1 hit 100 % with 0 % draws at 540k). The remaining ~450k steps had no headroom to learn against this opponent, and the compute was redirected to Experiment B.

**Caveat to state in the report:** stopping early means there is *no evidence about late-training stability* (e.g. policy collapse after saturation) for this configuration. Checkpoints are at 550k; the full eval history (27 evaluations) is preserved in `code/checkpoint/sac_hockey_weak_seed{1,2,3}_state.json`.

---

## 6. Experiment B — SAC vs. `BasicOpponent(weak=False)` — **COMPLETE**

Started 2026-12-29. Six runs, 1M steps each, launched concurrently (6 × 1 thread, CPU). Expected wall clock ~3.1 h.

| Arm | Config | Seeds | Init |
|---|---|---|---|
| **scratch** | `sac_hockey_strong.json` | 1, 2, 3 | random |
| **init-from** | `sac_hockey_strong_init.json` | 1, 2, 3 | weak checkpoint of the *same* seed |

### Design notes

**Two config files with identical contents.** `train.py:144` derives `run_name` from the config filename plus seed, so both arms would otherwise produce identical run names and collide on checkpoint paths and TensorBoard directories. Hyperparameters are byte-identical between the two files — only the name differs — which is what keeps the arms comparable.

**Seed-paired transfer.** Strong seed *N* initialises from weak seed *N*. This measures variance of the *whole pipeline* (pretrain + transfer). Pointing all three at a single checkpoint would instead confound the result with the choice of pretrained agent.

**The comparison is fair despite skipped warmup.** `train.py:65` skips random warmup when `--init-from` is set, so the pretrained policy fills the buffer with its own actions rather than noise. But gradient updates still begin only at step 25,000 in *both* arms (`train.py:74`). Both arms therefore get 25k steps of buffer-filling before learning starts.

**The baseline is the point.** The `init-from` arm alone cannot support a claim that pretraining helps — only the paired comparison against `scratch` can.

### Results

All 6 runs completed the full 1M-step budget. 50 evaluations each, no crashes, zero stderr output.
Total wall clock for all six concurrently: **~2.6 h**.

#### Final performance (mean of last 5 evals, 920k–1M)

| Arm | Seed | Win | Draw | Loss | Return |
|---|---|---|---|---|---|
| scratch | 1 | 99.6 % | 0.0 % | 0.4 % | 9.18 |
| scratch | 2 | 99.6 % | 0.4 % | 0.0 % | 9.29 |
| scratch | 3 | 97.8 % | 0.8 % | 1.4 % | 8.71 |
| init-from | 1 | 99.6 % | 0.0 % | 0.4 % | 9.45 |
| init-from | 2 | 100.0 % | 0.0 % | 0.0 % | 9.46 |
| init-from | 3 | 99.8 % | 0.0 % | 0.2 % | 9.57 |

Aggregated across seeds (mean ± sample std, n = 3):

| Arm | Win rate | Return |
|---|---|---|
| **scratch** | **99.0 % ± 1.0** | 9.06 ± 0.31 |
| **init-from** | **99.8 % ± 0.2** | 9.49 ± 0.07 |

#### Sample efficiency — where the actual difference is

Step at which the rolling mean over 5 consecutive evaluations first reaches each threshold:

| Arm | Seed | → 80 % | → 90 % | → 95 % |
|---|---|---|---|---|
| scratch | 1 | 540k | 620k | 660k |
| scratch | 2 | 520k | 600k | 640k |
| scratch | 3 | 560k | 680k | 780k |
| init-from | 1 | 140k | 180k | 240k |
| init-from | 2 | 180k | 240k | 300k |
| init-from | 3 | 180k | 240k | 280k |

| Arm | mean steps → 95 % |
|---|---|
| scratch | 693k |
| init-from | 273k |

**Transfer reaches competition-level play ~2.5× faster** (2.9× at the 80 % threshold).

#### Zero-shot transfer

The first evaluation occurs at step 20,000, *before* gradient updates begin at step 25,000. It therefore measures the
weak-trained policy against the strong opponent with **no strong-phase learning at all**:

| Seed | Zero-shot win rate vs. strong |
|---|---|
| 1 | 48 % |
| 2 | 39 % |
| 3 | 29 % |

Mean 38.7 %. The weak-opponent policy transfers substantially but not completely — and the 19-point spread across
seeds is much wider than the spread in either arm's final performance.

### Findings

**Final performance is effectively identical.** 99.0 % ± 1.0 vs 99.8 % ± 0.2. The gap (0.8 pp) is comparable to
the scratch arm's own seed spread, so this experiment provides **no evidence that pretraining improves final
performance** against this opponent. Both arms hit the ceiling.

**The entire effect is sample efficiency.** Transfer reaches 95 % after ~273k steps; from scratch needs ~693k.
A results table containing only final numbers would show essentially no difference and would hide the result
completely — the learning curve is the finding.

**Both arms reach the ceiling, so the comparison is censored.** `BasicOpponent(weak=False)` is beaten ~99 % of the
time by both arms. Any larger advantage transfer might confer cannot be observed, because there is no headroom left
to measure it in. A harder opponent (self-play) would be needed to separate the arms on final performance.

**A second false plateau.** The scratch arm sat at 28–48 % between 60k and 200k before climbing to 99 %. This
mirrors the 80k–140k plateau in Experiment A. In both experiments a run that looked stalled recovered fully —
relevant to any performance-based early-stopping rule (see §4).

**No degradation after saturation.** The init-from arm reached ~99 % at roughly 200k and held it for the remaining
800k steps. Checked at every milestone by comparing the current mean-of-5 against the best rolling mean-of-5 across
the whole run: the largest regression across all six runs was **0.4 pp**. This closes the late-training-stability
question that Experiment A could not answer (§5).

Supporting diagnostics on the saturated arm: the learned temperature settled at `alpha ≈ 0.005` with policy entropy
at −3.9 to −4.4 against the target of −4, i.e. the entropy constraint was satisfied rather than collapsing.
`q_mean` continued to drift upward (2.19 at 343k → 4.13 at 614k) while win rate stayed flat, which is consistent
with mild Q-value overestimation; it did not affect policy quality. The replay buffer never wraps
(`buffer_size` = `step_budget` = 1M), so early exploratory data is retained for the entire run.

---

## 7. Modification decisions (planning notes)

Decision notes as of 2026-12-29, not report text.

### 7.1 What modifications can target

| Aspect | Question | Typical modifications | Current SAC |
|---|---|---|---|
| Exploration | which data is collected | pink/OU noise, RND/ICM, optimism (Q-ensembles) | learned entropy (α) |
| Data usage | which data is learned from, how often | PER, n-step returns, update-to-data ratio | uniform buffer, 1-step, 1 update/step |
| Value estimation | how accurate is Q | twin min, ensembles (REDQ), two-hot/distributional | twin min |
| Optimisation stability / plasticity | does the critic keep learning stably | target networks, BatchNorm/LayerNorm (CrossQ, BRO), resets, width | target networks |
| Reward signal | how informative is the reward | shaping, intrinsic rewards | ±10 + closeness |
| Game aspect | how to handle changing opponents | self-play, opponent pool, PFSP | fixed basic opponents |

### 7.2 Decision: CrossQ as the (only) modification

- **Covers** optimisation stability and value estimation (no target networks, BatchNorm, joint forward pass, wide critics).
- **Significant on its own:** listed in the project PDF; main contribution of its own paper (Bhatt et al., ICLR 2024). PDF threshold: "something that is or might be a main contribution in a paper". The Rainbow sentence ("two modifications … would be just significant") sets a size threshold for small components, not a required count.
- **Addresses a measured weakness:** slow learning, not final performance.
  - Scratch vs. strong needs ~693k steps to 95 % (§6).
  - False plateaus in both experiments (A: 80k–140k, B: 60k–200k).
- **Lecture link:** lecture 8, slide 23 (DDPG ablation) concludes that target networks matter; CrossQ claims they can be dropped once BatchNorm is applied correctly.
- **Open:** confirm with the tutors that CrossQ alone counts as significant.

### 7.3 Decision: no second modification for now

- Every modification has to be analysed on its own (unsupported claims cost report points); compute and page budget go to self-play instead.
- Candidates considered:
  - **Pink noise:** independent of CrossQ and cheap, but α settles at ~0.005, so the noise amplitude is tiny after the early phase; possible overlap with teammates (TD3/DDPG).
  - **PER / n-step:** plausible fit for the sparse win signal (≈1 goal transition per episode, recurring plateaus), but partly overlaps with CrossQ (TD-error priorities, changed targets) and costs more.
  - **RND:** hockey is not a hard-exploration problem here (97–99 % win rates).
  - **Two-hot:** also changes the critic, so its effect would mix with CrossQ.
- **Fallback if the tutors require two:** pink noise in a reduced design SAC → CrossQ → CrossQ+pink (6 new runs, shows the added effect on top of CrossQ, not pink noise alone).

### 7.4 Self-play is separate from the modification

- PDF: self-play is expected for a top grade and graded "in addition" (1.7 level), not as the algorithmic modification.
- Now also necessary in practice: both basic opponents are beaten ~99 % (§6), so further progress can only be measured against harder opponents.

### 7.5 Experiment C — CrossQ vs. SAC — **COMPLETE**

- **Testbed:** `hockey_strong` from scratch (slowest setting, most headroom). Not init-from, which would mix transfer and modification effects.
- **Baseline:** the existing scratch arm of §6, no new SAC runs.
- **Protocol:** seeds 1–3, 1M steps, identical eval settings (§4).
- **Metrics:** steps to 80/90/95 % (rolling mean of 5 evals), area under the win-rate curve, final win rate (ceiling expected), wall-clock time per step.
- **CrossQ settings (verified against the paper, arXiv v4, and the SBX implementation):**
  - Batch Renormalization in actor and critics: momentum 0.99, eps 1e-3, warm-up 100k, then `r_max = 3`, `d_max = 5` (hard switch, as in SBX).
  - Placement: BRN on the raw input, then `Linear → ReLU → BRN` per hidden layer, plain linear output.
  - No target networks; twin critics and clipped double-Q kept; joint forward pass of (s, a) and (s′, a′), stop-gradient on the s′ half.
  - Critic width 2048 (paper; SBX default 1024), actor width 256, lr 1e-3, Adam β₁ = 0.5 (α optimiser with default betas), policy delay 3.
  - BN modes: actor eval when sampling a′ and when acting; critics train in the joint pass; actor train and critics eval in the actor update.
- **Optional ablations:** CrossQ + target networks; CrossQ with width 256.
- **Control arm to consider:** SAC with lr 1e-3. CrossQ uses lr 1e-3 vs. 3e-4 for the SAC baseline, so without this control part of a speed-up could be attributed to the learning rate alone.
- **Diagnostic:** predicted Q at eval start states vs. the achieved discounted return (overestimation check, relevant without target networks).
  - Caveat on the §6 `q_mean` drift: `q_mean` averages over buffer samples, whose value under the improving policy may legitimately rise. On its own it is weak evidence for overestimation.

#### Implementation status

- `code/agents/alp_sac/sac_crossq.py`: `BRN`, `BRNCritic`, `BRNActor`, `ALP_SAC_CROSSQ(ALP_SAC)`; registry name `sac-crossq`.
- New `agent_config` keys: `critic_hidden_dim` (required), `policy_delay`, `adam_beta1`, `brn_momentum`, `brn_warmup_steps` (paper defaults); `hidden_dim` is the actor width; `target_update_rate` unused.
- Unit checks passed:
  - BRN equals `nn.BatchNorm1d` before warm-up and with `r_max = 1`, `d_max = 0`; gradient flows after warm-up.
  - One BRN step per critic update; actor BRN steps = updates / 3.
  - Save/load round trip continues training identically; a SAC checkpoint is rejected.

#### Pendulum sanity check (2026-12-29)

Config `sac_crossq_pendulum.json` (critic width 256, `brn_warmup_steps` 5000), same `train` block as `sac_pendulum.json`. Seeds 0–2, 20k steps, 10 eval episodes. Output in `code/checkpoint/pendulum_test/`.

| | CrossQ (mean ± std) | SAC (mean ± std) |
|---|---|---|
| step 3000 | −336 ± 194 | −1116 ± 30 |
| step 4000 | −216 ± 14 | −434 ± 260 |
| first eval > −300 (per seed) | 3k / 3k / 4k | 5k / 4k / 5k |
| mean of last 5 evals (per seed) | −190.6 / −194.9 / −189.9 | −190.0 / −190.5 / −191.2 |

- CrossQ learns on all seeds, ~1–2k steps earlier; same final level (≈ −190 is the ceiling on these eval starts).
- No drop at the BRN switch (step 5000).
- SAC dip on seed 1 (−439 at 8k), none for CrossQ; CrossQ fluctuates slightly more at the end (std 5–8 vs. ~1).
- Sanity check only, not evidence: Pendulum is easy, and the learning rates differ (1e-3 vs. 3e-4).

#### Next steps

1. CPU vs. GPU benchmark on the PC at critic width 2048, `hockey_strong`, ~10k steps each.
2. Config `sac_crossq_hockey_strong.json`: `train` block identical to `sac_hockey_strong.json`, `critic_hidden_dim` 2048, `brn_warmup_steps` 100k.
3. Experiment C: CrossQ, seeds 1–3, 1M steps vs. `hockey_strong` from scratch; decide on the SAC lr 1e-3 control arm (3 extra runs).
4. Housekeeping: delete the `*.log` files in `code/` or add `*.log` to `.gitignore`.

All four done. CrossQ ran on Modal (3 × L4, one container per seed); both SAC arms ran locally on CPU.

#### Results (2026-12-30) — 3 arms × 3 seeds × 1M steps, 50 evals each

The lr 1e-3 control arm was run, so the CrossQ–baseline gap can be split into a
learning-rate part and an architecture part.

##### Final performance (mean of last 5 evals, 920k–1M; mean ± std across seeds)

| Arm | Win % | Draw % | Loss % | Return |
|---|---|---|---|---|
| SAC base (lr 3e-4) | 99.0 ± 1.0 | 0.4 ± 0.4 | 0.6 ± 0.7 | 9.06 ± 0.31 |
| SAC ctrl (lr 1e-3) | 99.6 ± 0.2 | 0.3 ± 0.3 | 0.1 ± 0.1 | 9.35 ± 0.05 |
| CrossQ (lr 1e-3) | **100.0 ± 0.0** | 0.0 ± 0.0 | 0.0 ± 0.0 | **9.51 ± 0.09** |

Per-seed final win %:

| Arm | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| SAC base | 99.6 | 99.6 | 97.8 |
| SAC ctrl | 99.4 | 99.8 | 99.6 |
| CrossQ | 100.0 | 100.0 | 100.0 |

##### Sample efficiency — steps to threshold (rolling mean of 5 evals)

Per seed, then the mean across seeds.

| Threshold | SAC base | SAC ctrl | CrossQ |
|---|---|---|---|
| → 80 % | 540k / 520k / 560k (**540k**) | 420k / 480k / 580k (**493k**) | 200k / 200k / 200k (**200k**) |
| → 90 % | 620k / 600k / 680k (**633k**) | 500k / 560k / 660k (**573k**) | 240k / 240k / 240k (**240k**) |
| → 95 % | 660k / 640k / 780k (**693k**) | 540k / 600k / 820k (**653k**) | 300k / 300k / 300k (**300k**) |

##### Decomposition of the speed-up (ratios of mean steps-to-threshold)

| Threshold | lr effect (base/ctrl) | architecture effect (ctrl/CrossQ) | total (base/CrossQ) |
|---|---|---|---|
| → 80 % | 1.09× | 2.47× | 2.70× |
| → 90 % | 1.10× | 2.39× | 2.64× |
| → 95 % | 1.06× | 2.18× | 2.31× |

##### Early learning curve, CrossQ (win %, per seed)

| Step | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| 20k | 7 | 7 | 6 |
| 60k | 31 | 37 | 24 |
| 100k | 30 | 55 | 56 |
| 140k | 75 | 82 | 78 |
| 180k | 86 | 89 | 90 |
| 220k | 97 | 91 | 96 |
| 260k | 96 | 96 | 96 |
| 300k | 96 | 99 | 97 |

For comparison, the SAC base arm sits at 36 % at 140k and ~50 % at 240k (§6), with the
60k–200k plateau described there. No such plateau appears in any CrossQ seed.

##### Degradation check (final mean-of-5 vs. best rolling mean-of-5)

| Arm | Max drop | Per seed (pp) |
|---|---|---|
| SAC base | 0.4 pp | 0.0 / 0.2 / 0.4 |
| SAC ctrl | 0.6 pp | 0.6 / 0.0 / 0.0 |
| CrossQ | 0.0 pp | 0.0 / 0.0 / 0.0 |

##### Wall-clock (not comparable across arms)

| Arm | Hardware | Parallelism | Throughput/run | Wall-clock, 1M steps |
|---|---|---|---|---|
| SAC base | Ryzen 5 9600X, CPU | 6 runs at once (1 thread each) | 89.2 steps/s | ~3.1 h for all 6 |
| SAC ctrl | Ryzen 5 9600X, CPU | 3 runs at once | 148 steps/s | 1 h 53 m (measured, 20:59→22:52) |
| CrossQ | Modal, 1 × L4 per seed | 3 separate containers | 79.2 steps/s | ~3.5 h (one restart after a preemption) |

The three arms ran on different hardware at different parallelism, so these numbers
compare machines and scheduling, not algorithms. Steps-to-threshold is the comparable
metric. A matched measurement would be CrossQ vs. SAC on the same device at the same
parallelism; the only such pairing measured so far is the width-2048 benchmark
(CrossQ 79.8 steps/s GPU vs. 10.4 steps/s CPU).

##### Still open

- Predicted Q at eval start states vs. achieved discounted return (the §7.5 diagnostic).
  `q_mean` ends at 5.7–6.4 across CrossQ seeds and was still drifting upward at 1M while
  the win rate was pinned at 100 %. Same signature as §6, and the §6 caveat applies
  unchanged: `q_mean` is a buffer average and can rise legitimately. Not yet measured.
- Ablations listed above (CrossQ + target networks; CrossQ at width 256) not run.
- CrossQ's steps-to-threshold is identical across all three seeds at every threshold.
  The three runs are genuinely distinct (they differ by up to 26 pp at 100k); the
  thresholds coincide because the 20k eval grid is coarse relative to how fast the
  curves rise. Worth noting before quoting the zero spread as a stability result.

### 7.6 Planned Experiment D — self-play (outline)

- **Start:** the init-from agents of §6 (99.8 % ± 0.2).
- **Opponent pool:** weak, strong, frozen snapshots of the agent added every N steps; one opponent sampled per episode (uniform vs. prioritised towards opponents the agent loses to).
- **Evaluation:** win rate vs. both basic opponents (forgetting check) plus held-out opponents never in the pool (teammates' TD3/DDPG agents, snapshots outside the pool).
- **Details open.**

---

## 8. Known limitations / possible improvements

**Device is not configurable.** `sac.py:83` hardcodes `torch.device("cuda" if torch.cuda.is_available() else "cpu")`. Forcing CPU currently requires the `CUDA_VISIBLE_DEVICES=-1` environment variable. A `device` key in `agent_config` would be cleaner, and matters when moving to the TCML cluster where the CPU/GPU trade-off may reverse (different CPU, different GPU, possibly larger batches).

**Per-step `.item()` calls.** `update()` calls `.item()` 7× on every step (`sac.py:157-161`, `sac.py:185-190`), but `train.py:84` only logs every 1000 steps. On GPU each call forces a synchronisation. Returning tensors and converting only inside the logging branch would remove ~999 unnecessary syncs per 1000 steps. **Not yet measured** — on CPU `.item()` is cheap, so the saving applies mainly to the GPU path.

**`soft_update` is a Python loop** over ~12 parameter pairs with `mul_`/`add_` (~24 kernel launches per step). `torch._foreach_mul_` / `torch._foreach_add_` would fuse these. Again, mainly a GPU-path concern.

**`requirements.txt` does not work on Windows** as written (see §2). Worth a note in the file itself or a separate Windows install path.

**Buffer checkpointing is heavy.** `buffer.save()` writes the full buffer uncompressed as `.npz` — 168 bytes/transition, so ~168 MB per run at 1M steps, written every `save_every=50,000` steps. Total ~1.8 GB of disk writes per run. Fine on SSD, but `np.savez_compressed`, or saving the buffer less often than the agent, would cut it substantially.

---

## 9. Reproducing

```powershell
# Experiment A — weak opponent, 3 seeds in parallel (2 threads each)
$py = "C:\Users\luiss\miniconda3\envs\rl-hockey\python.exe"
$wd = "c:\Users\luiss\projects\rl_hockey\code"
$env:CUDA_VISIBLE_DEVICES = "-1"; $env:OMP_NUM_THREADS = "2"
foreach ($s in 1,2,3) {
  Start-Process -FilePath $py `
    -ArgumentList "-u","train.py","--config","configs/sac_hockey_weak.json","--seed","$s" `
    -WorkingDirectory $wd -WindowStyle Hidden `
    -RedirectStandardOutput "$wd\seed$s.log" -RedirectStandardError "$wd\seed$s.err.log"
}
Remove-Item Env:CUDA_VISIBLE_DEVICES, Env:OMP_NUM_THREADS
```

```powershell
# Experiment B — strong opponent, both arms, all 6 at once (1 thread each)
$env:CUDA_VISIBLE_DEVICES = "-1"; $env:OMP_NUM_THREADS = "1"
foreach ($s in 1,2,3) {
  Start-Process -FilePath $py -ArgumentList "-u","train.py","--config","configs/sac_hockey_strong.json","--seed","$s" `
    -WorkingDirectory $wd -WindowStyle Hidden `
    -RedirectStandardOutput "$wd\strong_seed$s.log" -RedirectStandardError "$wd\strong_seed$s.err.log"
  Start-Process -FilePath $py -ArgumentList "-u","train.py","--config","configs/sac_hockey_strong_init.json","--seed","$s","--init-from","checkpoint/sac_hockey_weak_seed$s.pt" `
    -WorkingDirectory $wd -WindowStyle Hidden `
    -RedirectStandardOutput "$wd\stronginit_seed$s.log" -RedirectStandardError "$wd\stronginit_seed$s.err.log"
}
Remove-Item Env:CUDA_VISIBLE_DEVICES, Env:OMP_NUM_THREADS
```

Notes:
- `-WindowStyle Hidden` gives each process its **own hidden console**, so the runs survive closing the launching terminal. `-NoNewWindow` would attach them to the parent console and they would die with it.
- `-u` makes Python's stdout unbuffered, so logs stream live.
- Set the environment variables **before** the loop; children inherit them at spawn.
- Interrupted runs resume with `--resume` (reloads agent, buffer and step counter from the last checkpoint).

### Output layout

```
code/checkpoint/<run_name>.pt             # agent weights
code/checkpoint/<run_name>_buffer.npz     # replay buffer
code/checkpoint/<run_name>_state.json     # step, episode, full eval history  <- read this for results
code/checkpoint/<run_name>_eval.json      # eval history, written only on normal completion
code/runs/<run_name>/                     # TensorBoard events
```

where `<run_name>` is `<config-basename>_seed<N>`. All are gitignored.

**Use `_state.json` for analysis, not `_eval.json`** — `_eval.json` is written only when a run finishes its full budget, whereas `_state.json` is written at every checkpoint and survives early termination.
