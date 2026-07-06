# A Proactive, Evader and Interceptor, Agent-Based Framework for Anomaly Detection in Maritime Surveillance

*Research repository accompanying the paper outlining a transition from reactive detection to proactive forecasting in the maritime domain.*

---

## 1. Abstract & Introduction

The integrity of the global maritime domain is a foundational pillar of international security. Historically, Maritime Domain Awareness (MDA) has relied on **reactive** anomaly detection—identifying illicit behavior only after it deviates from historical norms (e.g., using clustering or LSTM trajectory reconstruction). This creates a dangerous operational lag.

This framework introduces a **proactive, forecasting paradigm** inspired by Generative Adversarial Networks (GANs). By simulating a dynamic competition between an **Evader Agent** (the generator of deceptive pathways) and an **Interceptor Agent** (the discriminator and pursuer), the system learns to forecast novel evasion tactics before they occur in the real world. 

## 2. Methodology & Approach: Multi-Agent Reinforcement Learning

To achieve true proactive forecasting, we built a **fully dynamic, Multi-Agent Reinforcement Learning (MARL)** simulation. 

- **Dynamic Density Field:** The ocean is populated with moving Civilian Ships. The local density (and thus the Evader's cover) is calculated in real-time based on the Evader's proximity to moving civilian vessels.
- **Visualizing the Noise:** The Interceptor emits a pulsing radar cone. As the Evader successfully shadows or blends in with a civilian ship, the Interceptor's detection radius visually shrinks due to the simulated sensor noise.
- **Self-Play Loop:** The Evader and Interceptor are both powered by independent PPO neural networks. We train them using an adversarial self-play loop:
  1. The Interceptor is frozen, and the Evader trains to discover new dynamic loopholes (e.g., exploiting a specific time-window in a shipping lane).
  2. The Evader is frozen, and the Interceptor trains to forecast and patrol those exact vulnerabilities.

This forces the Evader to learn **temporal anticipation** alongside spatial evasion—tracking the vectors of civilian ships and planning rendezvous to maximize cover exactly when the Interceptor passes by.

---

## 3. Empirical Results

The MARL simulation generates highly adaptive and emergent behavior from both agents. 

![Dynamic Evasion Results](explosive_results.gif)

**Key Observations from the MARL Simulation:**
1. **Dynamic Shadowing:** The Evader actively alters its thrust and steering to place moving civilian ships directly between itself and the Interceptor's patrol path.
2. **Sensor Cone Distortion:** The visual simulation confirms the mathematics of our sensor model—when the Evader successfully merges with heavy civilian traffic, the Interceptor's sensor radius drops significantly, simulating radar clutter.
3. **Emergent Deception:** The Evader no longer just takes a wide berth; it actively synchronizes its speed with the civilian flow to maximize its stealth window.
4. **Adversarial Forecasting:** As training progresses, the Interceptor learns to patrol areas with high civilian traffic density, anticipating that the Evader will attempt to use those corridors for cover.

## 4. Repository Structure

```
├── README.md                   ← You are here
├── marl_maritime_env.py        ← The Multi-Agent Reinforcement Learning Environment
├── train_marl.py               ← Orchestrates the Adversarial Self-Play loop
├── plot_losses.py              ← Generates visualizations of the MARL training losses
├── evader_model.zip            ← PPO Evader model
├── interceptor_model.zip       ← PPO Interceptor model
├── marl_logs/                  ← Tensorboard and CSV logs for training metrics
└── artifacts/                  ← Visual artifacts and results
```

## 5. Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full-fledged MARL self-play training loop
python train_marl.py

# Plot the training losses
python plot_losses.py
```
