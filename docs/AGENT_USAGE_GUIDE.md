# Agent Usage Guide

This guide covers training RL agents and running them against the real Slay the Spire 2 game.

---

## 1. Training a Combat Agent

The combat environment (`STS2CombatEnv`) trains an agent on single combat encounters. The agent learns to play cards, manage energy, and defeat monsters.

### Basic Training

```bash
pip install -e ".[train]"
python scripts/train_combat.py
```

### Advanced Training

```bash
python scripts/train_combat.py \
    --total-timesteps 2000000 \
    --n-envs 8 \
    --lr 3e-4 \
    --batch-size 512 \
    --n-steps 2048 \
    --ent-coef 0.01 \
    --eval-freq 10000 \
    --eval-episodes 20 \
    --output-dir output/combat_ppo_gpu
```

### What Happens During Training

1. The script creates `--n-envs` parallel combat environments.
2. Each environment randomly selects an Act 1 encounter and creates an Ironclad starter deck.
3. The MaskablePPO agent collects rollouts and updates its policy.
4. Every `--eval-freq` steps, the agent is evaluated on `--eval-episodes` episodes.
5. The best model (by evaluation reward) is saved to `output_dir/best_model/`.
6. The final model is saved to `output_dir/final_model/`.
7. After training, a 100-episode evaluation prints win rate and average reward.

### Training Output

```
output/combat_ppo/
  tb_logs/          # TensorBoard logs
  eval_logs/        # Evaluation results
  best_model/       # Best model checkpoint
    best_model.zip
  final_model.zip   # Final model
```

View training progress with TensorBoard:

```bash
tensorboard --logdir output/combat_ppo/tb_logs
```

### Hyperparameter Guidance

| Parameter | Recommended Range | Notes |
|-----------|------------------|-------|
| `--lr` | 1e-4 to 5e-4 | Lower for stability, higher for speed |
| `--batch-size` | 128 to 512 | Larger = more stable gradients |
| `--n-steps` | 1024 to 4096 | More steps = better advantage estimates |
| `--ent-coef` | 0.005 to 0.02 | Higher = more exploration |
| `--gamma` | 0.99 | Standard for short episodes |
| `--n-envs` | 4 to 16 | Match your CPU core count |
| `--total-timesteps` | 500K to 5M | More is generally better |

---

## 2. Training a Full-Run Agent

The full-run environment (`STS2RunEnv`) trains an agent on complete game runs, including combat, map navigation, card rewards, shop, rest sites, and events.

### Basic Training

```bash
python scripts/train_full_run.py
```

### Training with Options

```bash
python scripts/train_full_run.py \
    --total-timesteps 5000000 \
    --act-count 1 \
    --n-envs 8 \
    --lr 3e-4 \
    --gamma 0.995 \
    --ent-coef 0.02 \
    --reward-shaping \
    --output-dir output/run_ppo
```

### Key Differences from Combat Training

- **Action space is larger:** `Discrete(157)` vs combat-only `Discrete(115)`. Includes combat actions plus map choices, card rewards, Ancient/event choices, shop, rest, treasure, and acting-player selection.
- **Episodes are longer:** A full Act 1 run takes hundreds of steps.
- **Gamma is higher:** 0.995 (default) vs 0.99, because long-term planning matters more.
- **Entropy coefficient is higher:** 0.02 to encourage exploring different paths.
- **Reward shaping is configurable:** `--floor-progression-reward` and `--act-completion-reward` set bonuses per floor and completed act (defaults: +0.02 and +0.1). Combat also uses bounded potential-based shaping, scaled by `--combat-potential-weight` (default: 0.1) and discounted with the same `--gamma` as PPO. The terminal component remains +1 for a win and -1 for a loss.

The combat potential is the weighted sum of the fraction of enemy health removed
and the players' remaining health fraction. Its per-step reward is
`gamma * potential(next_state) - potential(state)`; it is zero outside combat,
and terminal states use zero potential. This provides feedback for damaging
enemies and preserving health without replacing the run's win/loss objective.
Per-step reward components and their episode totals are included in training
environment info and in each `training_episodes` entry in
`training_card_rewards.json`.

Cards and relics use short-term cross-episode memory during training: each completed
run contributes one floor count per distinct card and relic in its final inventory.
Event options are remembered by event ID and option ID, using the floor count of each
run in which that option was selected. Picking a card, obtaining a relic, or choosing
an event or rest-site option with prior history adds a bonus of up to +0.1, scaled
by its average floors reached and normalized by 50. Rest-site history is keyed by
option ID, and Smith decisions also record the card upgraded. Upgraded card IDs have
their own memory: upgrading a card with prior history adds an additional bonus of
up to +0.1, scaled by the average floors reached in runs where that card was upgraded.
Card-history bonuses for Basic-rarity starter cards are discounted: Strike- and
Defend-tagged cards receive 10% of the normal card-history bonus, and other Basic
cards receive 50%. The same multipliers scale Smith's base and upgrade-impact
bonuses, as well as the remembered Smith score shown to the policy. This reduces
card-specific reward shaping only; the run-wide floor-progression reward is unchanged.
Rest-site decisions record actual HP restored in `hp_healed`; Smith upgrades include
the selected card ID, instance ID, upgrade state, upgrade-effect profile, and
enchantments in `upgraded_cards`.
The policy receives a soft +0.5 rest-site preference reward for any offered option
other than Heal when above 50% of max HP, and +0.1 for Heal at or below 50%. All
options remain available; the report records the HP, preferred options, and preference
bonus for each rest-site decision.
While choosing a Smith upgrade, each of the 114 card-choice slots exposes its
remembered score, a 10-bit card identity, and an 11-feature profile describing
whether it can be upgraded, a bounded upgrade-impact estimate, and changes to
damage, block, costs, effect variables, keywords, and tags. Choosing a successfully
upgraded card adds a +0.01 bonus plus up to +0.05 based on the impact estimate,
in addition to its historical card-specific bonus; all three are reduced by the
starter-card multipliers above. The impact estimate is a bounded shaping heuristic,
not a substitute for run outcomes. Training workers
and checkpoint evaluation share the historical memory; it starts empty in each
training process and is not saved with the model.
Four observation features expose the learned floor score for the currently offered
event options, aligned with their action slots, so the policy can compare remembered
options before choosing.
Five more observation features expose remembered scores for currently offered
rest-site options.
After training, `training_card_rewards.json` records each episode's card/relic/event
picks, card upgrades, and rest-site decisions, the bonus actually applied to each,
the final deck with upgrade/enchantment details, final relics, max HP, and the final
floor/win outcome.
`card_reward_decisions` also records each card offer's card IDs and metadata, plus
whether it was picked, skipped, or rerolled. The `final_card_memory`,
`final_card_upgrade_memory`, `final_relic_memory`, `final_event_memory`, and
`final_rest_site_memory` sections summarize the end-of-training scores and
corresponding bonuses.
The event-option, rest-site, and Smith card-upgrade observation features change the run
observation shape; checkpoints created before these changes cannot be resumed with the
updated environment.

### Act Count

The `--act-count` flag controls episode length:

| Value | Description | Recommended for |
|-------|-------------|-----------------|
| 1 | Act 1 only (Overgrowth) | Initial training |
| 2 | Acts 1-2 | Intermediate |
| 3 | Full game (Acts 1-3) | Final training |

Start with `--act-count 1` and increase after the agent achieves >70% win rate.
To try stronger Act 1 progress shaping, use
`--act-count 1 --floor-progression-reward 0.03 --act-completion-reward 0.5`.
The final 100-episode evaluation uses the same reward-shaping setting as training and
is saved to `final_evaluation.json`. Each episode entry records its final deck
(`card_id`, upgrade state, and enchantments), relics, chosen event and rest-site
options, and max HP. The run environment also returns the final deck, relics, and
max HP in terminal-step info. Evaluation logs also record win and Act 2/3 reach
rates at each checkpoint; act reach rates are available only when the run includes
those acts. Saved model filenames include the shaping scale, for example
`best_model_reward_shaped_floor_0p02_act_0p1_combat_0p1_gamma_0p995.zip` and
`final_model_reward_shaped_floor_0p02_act_0p1_combat_0p1_gamma_0p995.zip`; unshaped models use
the `sparse_reward` suffix. Checkpoint evaluation uses action masks and deterministic
actions, matching final evaluation. Full-run training and evaluation episodes have a
4,000-step limit.

### Random Baseline

Run a random-action baseline for comparison:

```bash
python scripts/train_full_run.py --baseline-only
```

The training script automatically runs a 50-episode random baseline before training starts.

---

## 3. Running the Benchmark

Measure simulator throughput:

```bash
python scripts/benchmark.py
```

This runs 1,000 episodes with random actions and reports:
- Episodes per second (~1,200)
- Steps per second (~28,000)
- Random-play win rate

---

## 4. Connecting to the Real Game

### Prerequisites

1. Trained model (from steps 1 or 2)
2. Bridge mod installed (see [MOD_BUILD_GUIDE.md](MOD_BUILD_GUIDE.md))
3. Slay the Spire 2 running with the mod loaded

### Starting the Agent

```bash
python -m sts2_env.bridge.agent_runner \
    --model-path output/combat_ppo/best_model/best_model.zip \
    --verbose
```

### Agent Runner Options

| Flag | Default | Description |
|------|---------|-------------|
| `--model-path` | (required) | Path to trained MaskablePPO model (.zip) |
| `--host` | 127.0.0.1 | Bridge server hostname |
| `--port` | 9002 | Bridge server port |
| `--deterministic` | True | Use greedy action selection (no randomness) |
| `--stochastic` | False | Use stochastic selection (for diversity) |
| `--verbose` / `-v` | False | Log every action taken |
| `--log-level` | INFO | Logging verbosity (DEBUG/INFO/WARNING/ERROR) |

### Step-by-Step Walkthrough

1. **Start the game.** Launch STS2 via Steam. Wait for the main menu. The mod will show "Running Modded" and start the TCP server on port 9002.

2. **Wait for AutoSlayer.** The mod automatically creates an AutoSlayer instance and waits at the main menu. You should see log messages like:
   ```
   [STS2Bridge] [RlAutoSlay] Main menu visible. Creating RL AutoSlayer...
   ```

3. **Start the agent.** In a separate terminal:
   ```bash
   python -m sts2_env.bridge.agent_runner \
       --model-path output/combat_ppo/best_model/best_model.zip \
       --verbose
   ```

4. **Watch the game play.** The agent will:
   - Start a new run with a random seed
   - Navigate the map (prefer elites when healthy, safer nodes when low on HP)
   - Fight combats (using the trained model)
   - Pick card rewards (prefer powers, then attacks, then skills; skip if deck > 30 cards)
   - Use rest sites (heuristic: rest if HP < 50%, otherwise upgrade)
   - Handle shops, Ancient/event choices, and treasure through bridge option lists

5. **Monitor output.** With `--verbose`, the agent logs every action:
   ```
   COMBAT [HP:72/80 E:3] -> PLAY BASH (idx=4) -> NIBBIT (idx=0)
   COMBAT [HP:72/80 E:1] -> PLAY STRIKE_IRONCLAD (idx=2) -> NIBBIT (idx=0)
   COMBAT [HP:72/80 E:0] -> END_TURN (round 1)
   MAP: choosing node 0
   CARD_REWARD: choosing option 0
   ```

### How the Agent Handles Different Phases

| Phase | Strategy | Source |
|-------|----------|--------|
| Combat | Trained MaskablePPO model | Model prediction |
| Map navigation | Prefer elites when healthy; prefer rest/shop/treasure when low on HP | Heuristic (TODO: train) |
| Card rewards | Prefer powers, then attacks, then skills; skip if deck > 30 | Heuristic (TODO: train) |
| Rest sites | Rest if HP < 50%, otherwise upgrade | Heuristic (TODO: train) |
| Shop | Buy enabled relic/card/potion options before leaving | Heuristic (TODO: train) |
| Events | Pick the first enabled event option | Heuristic (TODO: train) |
| Treasure / Boss relics | Pick the bridge option matching collect / pick relic | Heuristic (TODO: train) |

For a fully trained agent, use the full-run model instead of the combat-only model. The full-run model handles all phases via the trained policy.

---

## 5. Interpreting Agent Output

### Training Metrics (TensorBoard)

Key metrics to watch:

| Metric | What It Means |
|--------|---------------|
| `rollout/ep_rew_mean` | Average episode reward (should increase) |
| `rollout/ep_len_mean` | Average episode length (shorter = faster wins or faster deaths) |
| `train/loss` | Total PPO loss (should decrease then stabilize) |
| `train/entropy_loss` | Policy entropy (should decrease slowly; too fast = collapsed policy) |
| `train/approx_kl` | KL divergence between old and new policy (should stay < 0.02) |

### Evaluation Output

After training, the script prints:

```
--- Final Evaluation ---
Episodes:    100
Win rate:    92.0%
Avg reward:  0.847
```

For the full-run agent:

```
Episodes:         100
Win rate:         45.0%
Avg reward:       0.123
Avg ep length:    342.5
Avg floors:       12.3
Max floors:       17
```

### Real-Game Logs

When running against the real game, look for:

- **Connection messages:** `Connected to STS2 bridge at 127.0.0.1:9002`
- **Phase transitions:** `Step 42: type=combat_action phase=COMBAT_PLAY`
- **Combat actions:** `COMBAT [HP:65/80 E:2] -> PLAY INFLAME -> N/A`
- **Warnings:** `No valid actions! Defaulting to END_TURN.` (should be rare)
- **Game over:** `Game over! Result: win` or `Game over! Result: death`

---

## 6. Known Limitations

### Simulator vs Real Game Differences

The headless simulator closely mirrors the decompiled game logic, but some edge cases may differ:

- **Floating-point rounding:** The simulator uses Python `int(floor())` for damage; the game uses C# `(int)`. Results should be identical for positive values.
- **Hook execution order:** When multiple relics/powers modify the same value, the iteration order matters. The simulator processes them in list order, which should match the game.
- **Rare card interactions:** Some complex multi-step card effects (e.g., cards that draw cards that trigger effects) may have subtle ordering differences.

### Non-Combat Phases

The combat model only handles combat. Non-combat decisions (map, rewards, etc.) use simple heuristics. For better non-combat play, train a full-run agent.

### Characters

The default combat environment uses Ironclad. All 5 characters are implemented in the simulator, but training configurations for other characters require specifying the appropriate starter deck and encounter pool.

### Ascension

Ascension (difficulty levels) is supported by the simulator but not enabled by default in the training scripts. Pass ascension-level parameters when creating encounters to train at higher difficulties.
