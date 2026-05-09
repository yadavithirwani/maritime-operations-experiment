# 🚢 Maritime Evader-Interceptor: RL + LLM Experiment

Train an RL agent to navigate a ship from A → B while **hiding in real civilian shipping traffic** to evade an intelligent interceptor — then pit it against an **LLM-powered opponent**.

## The Idea

- **Evader** (RL agent): Must reach a goal while staying undetected
- **Interceptor** (heuristic or LLM): Patrols the ocean, chases when it detects the evader
- **Real AIS data**: 21 days of actual ship positions create a multi-modal traffic density map — the evader can hide in busy shipping lanes to reduce detection

---

## 1. Real-World AIS Data

We processed **21 days of AIS (Automatic Identification System)** ship position data from the US East Coast into a traffic density map used by the RL environment.

### Density Map & Distribution

![Traffic density heatmap and histogram](artifacts/traffic_analysis.png)

- **Left**: Heatmap of the ocean — bright spots are busy shipping lanes
- **Right**: Most of the ocean is empty; a few corridors have concentrated traffic
- The evader can **hide in the bright areas** to shrink the interceptor's detection range

### Multi-Modal Features

![Multi-modal AIS features: density, speed, and variance](artifacts/traffic_multimodal_plot.png)

Three channels extracted from raw AIS data:
| Channel | What it captures |
|---|---|
| **Density** | Ship count per grid cell — where ships congregate |
| **Avg Speed** | Mean speed-over-ground — distinguishes anchored vs. transiting ships |
| **Speed Variance** | Mixed traffic indicator — high variance = many ship types |

---

## 2. Baseline: Random Agent

Before training, we establish a baseline — what happens when the evader takes random actions?

![Random agent trajectory and cumulative reward](artifacts/random_agent.png)

- **Left**: The random agent (cyan) wanders near the start; the interceptor (red) patrols freely
- **Right**: Cumulative reward steadily drops to **-50** as the agent accumulates penalties without making progress toward the goal
- **Result**: The random agent **never reaches the goal** and gets caught every time

---

## 3. Training Progress (500k Steps)

The agent trained for **500,000 timesteps** (~2,000 episodes) using PPO (Proximal Policy Optimization).

![Training dashboard: rewards, losses, and trajectory evolution](artifacts/training_curves.png)

### Top Row — Learning Metrics
| Panel | What it shows | Key observation |
|---|---|---|
| **Episode Reward** | Total reward per episode over time | Climbed from -50 → ~-5, showing clear learning |
| **Episode Length** | Steps per episode | Rose to 300+ (surviving), then fell (reaching goal faster) |
| **Reward Distribution** | Histogram of all episode rewards | Mean: -17.5, with a cluster near 0 (successful episodes) |

### Bottom Row — PPO Internals
| Panel | What it shows | Key observation |
|---|---|---|
| **Policy Gradient Loss** | How much the policy is updating | Stabilized around -0.002, healthy fluctuation |
| **Value Loss** | Prediction accuracy of future rewards | Increased as agent explored higher-variance outcomes |
| **Entropy Loss** | Randomness in decisions | Rose from -2.8 → -1.5 (more exploratory, good for complex envs) |

---

## 4. Evaluation: RL vs Heuristic Interceptor

After training, we evaluate the agent over 10 episodes against the heuristic interceptor.

![Evaluation: all episodes, best episode, and outcome pie chart](artifacts/evaluation_result.png)

| Panel | What it shows |
|---|---|
| **All Episodes** | Cyan = evader paths, Red = interceptor — agent consistently arcs toward the goal |
| **Best Episode** (reward: +3.6) | Clean arc through the shipping lane, reaching the goal while the interceptor is behind |
| **Outcomes** | **80% evaded**, 10% caught, 10% timeout |

### Results

| Outcome | Count |
|---------|-------|
| ✅ Evaded | **8/10 (80%)** |
| ❌ Caught | 1/10 (10%) |
| ⏱️ Timeout | 1/10 (10%) |

The agent learned to **arc through the shipping lane** (top-center of the map) before cutting toward the goal, using civilian traffic as cover — exactly the emergent behavior we hoped for.

---

## 5. Unified 3-Way Comparison: Random vs RL+Heuristic vs RL+LLM

The final evaluation compares three configurations side by side.

![Full evaluation: Random vs RL+Heuristic vs RL+LLM](artifacts/full_evaluation.png)

### Top Row — Trajectory Maps
| Panel | What you see |
|---|---|
| **Random vs Heuristic** | Orange squiggles near start — random agent goes nowhere |
| **RL vs Heuristic** | Cyan lines arcing toward the goal — RL learned purposeful navigation |
| **RL vs LLM (Phi-3)** | Magenta = LLM interceptor takes erratic, reasoned paths |

### Bottom Row — Metrics

| Metric | Random + Heuristic | RL + Heuristic | RL + LLM (Phi-3) |
|---|---|---|---|
| Evasion Rate | 0/5 (0%) | 3/5 (60%) | **3/3 (100%)** |
| Avg Reward | -44.0 | -4.0 | **+0.8** |
| Avg Detection Rate | 3.0% | 8.9% | 10.7% |
| Outcome | All caught | Mix | All evaded |

---

## Key Findings

1. **RL works**: The trained agent achieves an **80% evasion rate** vs the heuristic, compared to **0% for a random agent** — a complete transformation in behavior
2. **LLM interceptor is paradoxically weaker**: Phi-3 makes only ~20 decisions per episode vs 500 for the heuristic. In real-time adversarial settings, **decision frequency matters more than decision quality**
3. **Reaction speed > reasoning**: The heuristic interceptor reacts every step; the LLM "thinks" every 25 steps. This is analogous to why HFT algorithms outperform human traders on short timeframes
4. **Stealth is learned, not hardcoded**: The agent discovered that routing through shipping lanes (longer path) is worth it for the stealth bonus — an emergent strategy, not a scripted one

---

## Project Structure

```
├── maritime_experiment.ipynb   ← Start here! Full walkthrough with explanations
├── maritime_env.py             ← The Gymnasium RL environment
├── data_processor.py           ← Processes raw AIS CSV → density map (multi-day, multi-modal)
├── traffic_density.npy         ← Pre-computed density map (ready to use)
├── traffic_multimodal.npy      ← 3-channel map (density + speed + variance)
├── requirements.txt            ← Python dependencies
├── artifacts/                  ← All result images shown above
└── data/                       ← Raw AIS data (can delete after processing)
```

## Quick Start

```bash
pip install -r requirements.txt
brew services start ollama        # For the LLM interceptor
jupyter notebook maritime_experiment.ipynb
```

## What's in the Notebook

1. **What is RL?** — Explained with analogies and tables
2. **AIS Traffic Data** — Visualize real shipping lanes with multi-modal features
3. **Environment Design** — Observation/action/reward breakdown
4. **Training with PPO** — 500k steps with loss tracking & trajectory evolution
5. **RL vs LLM Interceptor** — Phi-3 reasons about where to search
6. **Unified Evaluation** — Random vs RL+Heuristic vs RL+LLM comparison

## Built With

- **Gymnasium** — RL environment API
- **Stable-Baselines3** — PPO training algorithm
- **Ollama + Phi-3** — Local LLM as intelligent interceptor
- **Real AIS Data** — 21 days of US East Coast ship traffic
