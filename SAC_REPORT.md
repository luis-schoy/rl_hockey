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

1. CPU vs. GPU benchmark on the PC at critic width 2048, `hockey_strong`, ~10k steps each. **Done** (79.8 steps/s GPU vs. 10.4 steps/s CPU).
2. Config `sac_crossq_hockey_strong.json`: `train` block identical to `sac_hockey_strong.json`, `critic_hidden_dim` 2048, `brn_warmup_steps` 100k. **Done** (also `sac_hockey_strong_lr1e3.json` for the lr control).
3. Experiment C: CrossQ, seeds 1–3, 1M steps vs. `hockey_strong` from scratch, plus the SAC lr 1e-3 control arm (3 extra runs). **Done (2026-12-30), results below.**
4. Housekeeping: delete the `*.log` files in `code/` or add `*.log` to `.gitignore`. **Done** (`*.log` is in `.gitignore`).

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

### 7.6 Planned Experiment D — self-play (design decided 2026-12-29)

- **Start:** `--init-from` the strong-trained checkpoint of the same seed. Experiment C favours CrossQ (100.0 % ± 0.0 vs. 99.6 % ± 0.2 for SAC at the same lr, §7.5), so by the criterion in §7.8 the base is the CrossQ agent of §7.5; the alternative is the §6 init-from SAC agent (99.8 % ± 0.2).
- **Why self-play:** at ~99 % vs. the strong bot the bots no longer give a learning signal; own snapshots are harder and get harder over time. Risks of pure self-play (only vs. latest self): cycling (A > B > C > A), forgetting the bots, narrow strategies, degenerate draw equilibria → use a pool, not only the latest self.
- **Pool members:**
  - weak bot, strong bot: permanent, never evicted.
  - snapshot 0 = init checkpoint: permanent.
  - snapshots of the training agent: every 50k steps, max 20, FIFO among these only.
  - teammates' agents (TD3/DDPG): fixed at run start, never added mid-run (keeps seeds comparable); keep at least one out of the pool as a held-out test opponent.
  - the latest self is not a pool member.
- **Opponent actions:** deterministic for all snapshots (like the bots and like the tournament agent). The stochastic variant was dropped: with α ≈ 0.005 the policy is probably near-deterministic anyway, so it would be a near-duplicate with double PFSP weight.
- **Sampling (PFSP), one opponent per episode:**
  - weight $w_i = (1-p_i)^2$; at $p = 0.9, 0.5, 0.2$: $w = 0.01, 0.25, 0.64$.
  - bot floor as a mixture, not as a clamp: $P_i = \epsilon_i + (1-\sum_j \epsilon_j)\, w_i / \sum_j w_j$, with $\epsilon = 0.025$ per bot and 0 for snapshots (a clamp + renormalisation can push the bots below the floor again).
  - $p_i$ = agent's win rate vs. opponent $i$ over its last 50 games, draw = 0.5, smoothed $p_i = (\text{wins}_N + 1)/(n + 2)$, $n \le 50$.
  - a new snapshot therefore starts at $p = 0.5$: no extra "play it next" rule needed.
  - why a window, not all games: old games from when the agent was weaker keep $p_i$ too low → easy old snapshots keep a high weight.
  - estimate noise at N = 50: std ≈ 0.07 at $p = 0.5$; the bots' windows (2.5 % of episodes) span a few hundred k steps, acceptable because of the floor.
- **Replay buffer:** 1M, one shared buffer for all opponents.
  - the opponent is part of the environment and isn't in the observation → $Q$ is learned against the mix of opponents in the buffer, weighted by data volume, not by the current PFSP distribution. Partly desired (the tournament opponent is unknown too).
  - stale data: max pool 20 × 50k = 1M matches the buffer span, so the buffer data roughly matches the pool. Rejected: a longer step budget alone (the buffer always spans the last 1M steps, so it doesn't fix staleness).
  - consequence: in a 1M-step run the 20th snapshot arrives only at the end, so FIFO never triggers.
  - fewer games per opponent with up to 23 opponents → $p_i$ reacts more slowly; log the games per opponent in TensorBoard.
  - with init-from the buffer starts empty; updates still wait for `warmup_steps` (25k), the same as in the §6 init-from run.
- **Control arm:** the same init-from checkpoint, continued vs. the strong bot only, same buffer size (1M) and step budget. It differs only in the opponent pool.
- **Implementation notes:**
  - the opponent gets `env.obs_agent_two()`; `env.step(np.hstack([a_agent, a_opp]))`. The opponent's action stays in its own mirrored frame; the env flips it internally (`hockey_env.py:664`).
  - `HockeyEnv_BasicOpponent` fixes the bot at construction; the own `Hockey` wrapper (`code/envs.py`) already takes an `opponent_function`, so swapping the opponent per episode = replacing that callable before `reset`. No new wrapper needed.
  - snapshot = a frozen copy of the actor only, not the full `.pt`: with CrossQ critics at width 2048 + Adam states that's ~100 MB per snapshot vs. < 1 MB for the actor.
  - `agent.actor.state_dict()` returns references, not copies (the optimizer updates in place) → use `copy.deepcopy(actor)`, which also copies buffers and the class (works for `Actor` and `BRNActor`).
  - CrossQ snapshots: the BRN running mean/var are buffers, so they're in the `state_dict`; snapshot actors must always run in eval mode.
- **Resume, save additionally:**
  - snapshot actors with their order + creation step (snapshot 0 too, not just the `init_from` path).
  - per-opponent result windows.
  - the opponent-sampling RNG state: its own `np.random.default_rng`, not global `np.random`, which the bots draw from.
  - the next snapshot step is derived from `step_counter` (like `next_save`), not saved.
  - the current opponent isn't saved: saves happen at episode end, and the next opponent is drawn from the restored RNG.
  - pool files are written before the state JSON (the JSON stays the commit).
- **Evaluation:** see "Evaluation plan" below.
- **Tournament server:** not used for training (see §7.7).
- **Open:** switching the two self-play configs from SAC to CrossQ (see "Configs"); which teammate agents and when; the step budget.

#### Implementation status (2026-12-29)

- `code/utils/opponent_pool.py`:
  - `Snapshot(actor, snapshot_id, step)`: `deepcopy` of the actor, eval mode, `requires_grad_(False)`; callable obs → $\tanh(\mu)$ (fits `opponent_function`); `state_dict` / `from_state_dict(template_actor, state)` for resume (template = `agent.actor`, only its structure is used). Named `snapshot_id`, not `id` (Python built-in).
  - `OpponentPool(window, k, max_snapshots, seed)`: `add_fixed(name, fn, floor)` (bots), `add_snapshot(snapshot, permanent)` (FIFO among non-permanent snapshots), `win_rate`, `probs`, `sample() → (name, opponent)`, `record(name, winner)` (`info['winner']`: 1 / 0 / −1 → 1 / 0.5 / 0), `stats()` (per member: win_rate, prob, total games), `state_dict` / `load_state_dict(state, template_actor)`.
  - members are addressed by name, not list index: evicting a snapshot mid-episode can't assign a result to the wrong member; results for removed members are dropped.
  - two counters per member: `results` window (max 50) for $p_i$, `games` (total) for logging.
  - resume: bots are callables and can't be saved → re-added (same names, checked) before `load_state_dict`; snapshots, windows, order and RNG come from the state.
- `code/train.py`:
  - `build_pool(sp_config, seed)`: bots as permanent members with `bot_floor`; pool RNG `default_rng([seed, 1])`, its own stream because `default_rng(seed)` is already the buffer's.
  - self-play is on only if the `train` block has a `self_play` key; otherwise the code path is unchanged (control arm).
  - order at episode end: record result (before `reset` overwrites `info`) → add snapshot if due (id = `next_snapshot // snapshot_every`) → reset → save → draw next opponent. Drawing after the save means a resumed run draws the same opponent from the restored RNG.
  - snapshot 0 = the starting agent (after `--init-from`), permanent; on `--resume` the pool is loaded from `<prefix>_pool.pt` instead.
  - `save_checkpoint` writes `_pool.pt` (tmp + `os.replace`) before the state JSON.
  - `extra_eval: ["hockey_weak"]`: further eval envs; keys get the env name as prefix (`eval/hockey_weak_win_rate`, also in `_eval.json`). The strong bot stays the main eval → TensorBoard keys unchanged vs. Experiments A–C.
  - `pool/<member>/{win_rate,prob,games}` logged every `log_every` steps; the episode print shows the opponent.
- Tests passed:
  - control unchanged: without `self_play`, old and new `train()` give identical histories (Pendulum and `hockey_strong`, global RNGs seeded).
  - PFSP math, mixture floor (bots 2.64 % each at $p \approx 1$ vs. snapshot 0 at 94.7 %), smoothing, window, sampling frequencies over 20k draws.
  - FIFO keeps permanent members; snapshot unchanged after further agent training; no BRN drift while acting (SAC and CrossQ).
  - pool save/load via `torch.load` (default `weights_only=True`, torch 2.15); RNG continuation identical.
  - crash (`kill -9`) + `--resume`: the same opponent is drawn for the first episode after the save.
  - `--init-from`: snapshot 0 has exactly the loaded actor's weights.
- Team interface (deferred): `Snapshot` only works for SAC/CrossQ actors (it unpacks $(\mu, \log\sigma)$). TD3/DDPG actors output the action directly. Proposed: an abstract `policy_module()` in `base.py` returning an `nn.Module` s → deterministic action in (−1, 1) (SAC: a wrapper returning $\tanh(\mu)$; TD3/DDPG: `self.actor`; obs normalisation must live inside the module). Needs agreement with teammates before teammate agents can join the pool.

#### Configs

- `code/configs/sac_hockey_selfplay.json`: `sac_hockey_strong_init.json` + `"extra_eval": ["hockey_weak"]` + `"self_play": {"snapshot_every": 50000, "max_snapshots": 20, "window": 50, "k": 2.0, "bot_floor": 0.025}`.
- `code/configs/sac_hockey_selfplay_control.json`: `sac_hockey_strong_init.json` + `"extra_eval": ["hockey_weak"]` only.
- The two `train` blocks differ only in `self_play`; both were smoke-tested with `--init-from`.
- Start, seed-paired: `--seed N --init-from <strong-trained checkpoint of seed N>`, N = 1–3, for both configs.
- New runs are needed for the control: Experiment B's init-from arm started from the *weak* checkpoint, while here both arms start from the *strong-trained* one.
- Why the control: self-play adds (1) more training steps and (2) other opponents. The control gets (1) but not (2), so the difference between the arms is the effect of the pool.
- Step budget 1M is a placeholder (matches 20 × 50k). Both files still use SAC. For CrossQ as the base: replace `agent` / `agent_config` in both files with those of `sac_crossq_hockey_strong.json`.
- Each eval now plays 2 × 100 episodes → runs slightly slower than in Experiment B.

#### Evaluation plan: measuring the pool's effect at the ceiling

- Problem: vs. the strong bot both arms will sit at ~99–100 %. With 100 eval episodes the standard error at $p = 0.99$ is ≈ 1 % → the bots can't separate the arms. Bot win rate = forgetting check only (must stay ≥ 95 %), not evidence that self-play helped.
- **1. Head-to-head (primary):** final self-play agent vs. final control agent, per seed pair, deterministic on both sides, fixed eval seeds, ~1000 games, both directions (each agent once as player 1) to cancel any side bias. Win/draw/loss + binomial 95 % CI (half-width ≈ ±3 % at 1000 games).
- **2. Cross-play round robin:** all final agents play each other: SAC scratch + init (§6), CrossQ (C), control + self-play (D), selected snapshots, teammates' TD3/DDPG. Fit a rating from the game matrix (Elo / Bradley–Terry / TrueSkill; the server uses TrueSkill). Self-play should rank above the control.
- **3. Held-out opponents:** teammate agents never in the pool = closest proxy to tournament opponents.
- **4. Finer metrics vs. the bots:** final eval with 1000 episodes; loss rate, draw rate, mean return / goal margin, episode length (time to score).
- **5. Optional, expensive — exploitability:** train a fresh exploiter (e.g. SAC, fixed budget ~200k steps) against each frozen final agent; the win rate the exploiter reaches measures how exploitable the agent is (lower = more robust).
- **6. Tournament server:** TrueSkill vs. real opponents; uncontrolled and noisy. Check first whether connecting more than one agent per member is allowed.
- Evidence = head-to-head > 50 % on all three seed pairs + higher rating in the cross-play + bots ≥ 95 %. If the arms are equal, report that.
- Tool needed: an agent-vs-agent eval script (`Hockey` wrapper with `opponent_function = Snapshot(other.actor)`, reuse `evaluate()`, fixed seeds, both directions).

### 7.7 Tournament server notes

- Score = TrueSkill: skill $\mu$ and uncertainty $\sigma$, start $\mu = 25$, $\sigma = 25/3 \approx 8.33$; score shown $= \mu - 3\sigma$ (new players = 0). Wins raise $\mu$ (more vs. strong opponents), every game lowers $\sigma$. No upper limit (e.g. 50.06 − 3 · 4.37 = 36.96). `bot-strong` had $\mu$ = 12.08 < 25: it loses many games on the server.
- No upload: the own client (`run_client.py` from github.com/martius-lab/comprl-hockey-agent, agent class following the `HockeyAgent` example) runs locally and connects to `comprl.cs.uni-tuebingen.de:65335`; the server pairs connected agents, sends observations, collects actions and runs the physics. Games only while the client is online → tmux/screen, `autorestart.sh`, two instances per agent; a machine must run it 17.02, 09:00–21:00.
- Opponents see the game states (own position, velocity, angle; actions roughly inferable), not weights or code. They could train against or imitate an agent seen on the server → before 17.02 connect an older agent (e.g. current strong SAC), the final agent only on tournament day. Scores are reset on tournament day.
- Not used for self-play training: few, uncontrolled games; no control over opponents or seeds; no clean comparison. Training during the tournament is allowed (PDF p. 5) but counts as compute in the report (p. 2).
- Use: evaluation vs. unseen opponents; set up the client early to catch connection problems.

### 7.8 Roadmap after Experiment C

- **Preparation (no compute):**
  1. tournament client with the current strong SAC agent.
  2. plot script: mean ± std learning curves over seeds from the TensorBoard logs (A, B, C).
  3. ask the tutors whether CrossQ alone counts as significant; check the teammates' modifications.
  4. agent-vs-agent eval script (see the evaluation plan above).
  5. agree on `policy_module()` with the teammates.
- **After C (complete, 2026-12-30):**
  1. analyse C: **done** (§7.5). The speed-up comes mainly from CrossQ, not from the lr: steps to 95 % are 2.18× fewer than SAC at the same lr, the lr alone gives 1.06×. Still open: the optional Q-vs-return overestimation check.
  2. choose the self-play base (CrossQ if at least as good, else SAC): criterion met by CrossQ → switch the configs (§7.6).
  3. Experiment D: self-play + control, seeds 1–3.
  4. evaluation plan 1–4; pick the tournament agent with a fresh evaluation.
  5. ablations only if time allows (CrossQ + targets, CrossQ width 256).
- Timeline target: self-play running by mid-January; leaves room for a second self-play run and the report before 17.02 / 19.02.

---

## 8. Known limitations / possible improvements

**Device is not configurable.** `sac.py:83` hardcodes `torch.device("cuda" if torch.cuda.is_available() else "cpu")`. Forcing CPU currently requires the `CUDA_VISIBLE_DEVICES=-1` environment variable. A `device` key in `agent_config` would be cleaner, and matters when moving to the TCML cluster where the CPU/GPU trade-off may reverse (different CPU, different GPU, possibly larger batches).

**Per-step `.item()` calls.** `update()` calls `.item()` 7× on every step (`sac.py:157-161`, `sac.py:185-190`), but `train.py:84` only logs every 1000 steps. On GPU each call forces a synchronisation. Returning tensors and converting only inside the logging branch would remove ~999 unnecessary syncs per 1000 steps. **Not yet measured** — on CPU `.item()` is cheap, so the saving applies mainly to the GPU path.

**`soft_update` is a Python loop** over ~12 parameter pairs with `mul_`/`add_` (~24 kernel launches per step). `torch._foreach_mul_` / `torch._foreach_add_` would fuse these. Again, mainly a GPU-path concern.

**`requirements.txt` does not work on Windows** as written (see §2). Worth a note in the file itself or a separate Windows install path.

**Resume is not bit-exact.** The torch RNG (action sampling) and the global `np.random` used by `BasicOpponent` are not saved, so a resumed run diverges from an uninterrupted one after the first episode (the pool still draws the same next opponent). Accepted: three seeds describe the performance well enough.

**Self-play: snapshot skipped when extending a finished run.** If a run ends at the step budget mid-episode, the snapshot due then is not added before the final save; extending that run with `--resume` skips that snapshot id. Crash resumes (from a periodic save at an episode end) are not affected.

**`OpponentPool` seed type hint.** `train.py` passes `seed=[seed, 1]`; the hint in `OpponentPool.__init__` says `int` (`default_rng` accepts lists).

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
