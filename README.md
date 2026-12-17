# CartPole: classical control vs. learned policies

Balancing an inverted pendulum on a cart, built from scratch in Python: nonlinear dynamics derived with Lagrangian mechanics, three controllers (state feedback, LQR, MPC), imitation learning (behavior cloning and DAgger, in PyTorch), and a benchmark that compares everything on the same scenarios. Reinforcement learning is the next step.

![Comparison of the controllers](docs/comparison.png)

*Initial angle 0.2 rad. LQR, MPC and the two learned policies overlap almost exactly; the hand-tuned controller oscillates.*

## Results

Pole 1 m long (3 kg), cart 1 kg, force limit 50 N, time step 0.02 s (RK4 integration). An episode lasts 10 s and succeeds if, at the end, |theta| < 0.02 rad and |x| < 0.05 m.

**Scenario 1: initial angle 0.1 rad**

| Controller | Success | Settling time [s] | Max force [N] | Max cart excursion [m] | Time per call [ms] |
|---|---|---|---|---|---|
| State feedback (hand-tuned) | yes | 1.88 | 13.0 | 0.18 | 0.01 |
| LQR | yes | 2.14 | 12.7 | 0.17 | 0.02 |
| MPC | yes | 2.20 | 11.8 | 0.18 | 30.09 |
| Behavior cloning (BC) | yes | 2.20 | 12.5 | 0.18 | 0.22 |
| BC + DAgger | yes | 2.10 | 12.7 | 0.18 | 0.21 |

**Scenario 2: largest recovered initial angle** (tested every 0.1 rad, other states at zero)

| Controller | Max initial angle [rad] |
|---|---|
| State feedback (hand-tuned) | 0.30 |
| LQR | 0.70 |
| MPC | 0.70 |
| BC | 0.70 |
| BC + DAgger | 0.70 |

**Scenario 3: rail limited to 0.5 m, initial angle 0.2 rad**

| Controller | Max cart excursion [m] | Rail respected |
|---|---|---|
| State feedback (hand-tuned) | 0.37 | yes |
| LQR | 0.36 | yes |
| MPC | 0.37 | yes |

**Scenario 4: success rate over random initial angles** (300 episodes per cell, uniform angle in ±theta_max, same angles for every controller; the MPC is left out because 300 episodes would take over an hour)

| Controller | ±0.5 rad | ±0.8 rad |
|---|---|---|
| State feedback (hand-tuned) | 0.73 | 0.45 |
| LQR (the expert) | 1.00 | 0.95 |
| BC | 1.00 | 0.84 |
| BC + DAgger | 1.00 | 0.87 |

**What this shows**
- LQR and MPC behave almost identically when no constraint is active. This is expected: with a quadratic cost and a terminal cost from the discrete Riccati equation, an unconstrained linear MPC reproduces the LQR law, which is also a check of the MPC implementation.
- The hand-tuned state feedback is competitive near the equilibrium but recovers only 0.3 rad in scenario 2 and succeeds in 45% of the cases at ±0.8 rad.
- The MPC takes about 30 ms per call, three orders of magnitude more than the LQR (0.02 ms). The learned policies take about 0.2 ms: roughly 140 times faster than the MPC, ten times slower than the LQR.
- In scenario 3 the 0.5 m rail was never reached, so the benchmark does not yet show the MPC's advantage with constraints. A tighter rail or a larger initial angle is needed for that.
- The learned policies match the LQR up to ±0.5 rad and lose 8 to 11 points at ±0.8 rad (details below). Behavior cloning copies its expert, so the LQR is its ceiling.

## Imitation learning

A small neural network (4 -> 64 -> 64 -> 1, Tanh, 4,545 parameters) is trained to copy the LQR from 100,000 (state, force) pairs: 200 episodes of 500 steps with initial angles in ±0.5 rad (`imitation/`). During data collection, Gaussian noise (5 N) is added to the force applied to the cart, while the label stays the clean LQR force. The dataset therefore also contains states slightly off the ideal trajectory. Training minimizes the MSE with Adam, inputs are normalized, and the validation set is made of whole episodes. The final validation loss is about 3.5e-6, more than 2,000 times below the variance of the target.

![Training and validation loss](docs/bc_loss.png)

A low loss does not say whether the pendulum stays up, so every policy is judged in closed loop with the success rate defined above (`imitation/evaluate.py`).

**Distribution shift.** A second network is trained on narrow data (initial angles in ±0.15 rad, no noise). It succeeds in 100% of the cases up to 0.1 rad, then fails beyond about 0.2 rad, just above its training range:

| Network | ±0.3 rad | ±0.5 rad | ±0.8 rad |
|---|---|---|---|
| BC, broad data with noise | 1.00 | 1.00 | 0.84 |
| BC, narrow data without noise | 0.64 | 0.39 | 0.26 |

The success rate of the narrow network follows what a hard threshold at about 0.2 rad would give (success rate ≈ 0.2 / theta_max). The network makes small errors, leaves the region covered by the data, and is wrong there. Both networks have a similar margin of extrapolation, about one third of their training range beyond it (observation on two settings only).

**DAgger.** Starting from the narrow dataset, each iteration lets the current network drive 50 episodes (initial angles in ±0.5 rad), labels the visited states with the LQR, adds them to the dataset and retrains:

![DAgger](docs/bc_dagger.png)

After one iteration (about 12,800 extra states) the success rate at ±0.5 rad goes from 0.34 to 1.00. At ±0.8 rad it rises from 0.23 to 0.87 and plateaus after three iterations.

**What this shows**
- Behavior cloning is supervised learning of "state -> force", and everything depends on which states the data covers. The fix is either wider data with noise (cheap here) or DAgger, which labels the states the network itself visits.
- At ±0.8 rad, DAgger (0.87) and the broad noisy dataset (0.84) differ by less than the measurement noise, so no winner can be declared.
- Copying an LQR mainly validates the pipeline. The interesting use is an expert that is slow to query, such as the MPC (30 ms per call): a 0.2 ms network approximating it, with DAgger limiting the number of expensive labels. This is not tested here.

## Model

State `s = [x, x_dot, theta, theta_dot]`, input `F` (horizontal force on the cart), `theta = 0` is upright.

| Parameter | Value |
|---|---|
| Cart mass | 1 kg |
| Pole mass | 3 kg (uniform rod) |
| Pole half-length `l` | 0.5 m |
| Pivot viscous damping | 0.2 N·m·s/rad |
| Force limit | 50 N |
| Time step | 0.02 s (RK4) |

The equations of motion come from the Lagrangian `L = T - V`, with a generalized force `F` on `x` and the pivot damping torque on `theta`. Controllers are designed on the model linearized around the upright position (`ds/dt = A s + B u`) and tested on the full nonlinear simulation.

## Controllers and policies

| Policy | Idea | File |
|---|---|---|
| State feedback | `F = Kx x + Kv x_dot + Kp theta + Kd theta_dot`, four gains tuned by hand | `controllers/pd.py` |
| LQR | gains from the algebraic Riccati equation, minimizing `∫ (s'Qs + u'Ru) dt` | `controllers/LQR.py` |
| MPC | linear MPC solved as a QP at every step (CVXPY): 50-step horizon, force and rail constraints, terminal cost from the discrete Riccati equation | `controllers/MPC.py` |
| BC / DAgger | neural network trained to copy the LQR, loaded from `models/*.pt` | `controllers/bc_policy.py` |

All of them share the same interface, `force = controller(state)`, so the simulator and the benchmark can swap them freely.

## Project structure

```
cartpole/
    config.py          physical parameters, time step, limits
    dynamics.py        nonlinear equations of motion
    simulator.py       RK4 step, one-episode function, demo run
    visualization.py   plots and animation
controllers/
    pd.py              hand-tuned state feedback
    LQR.py             LQR (also provides the linearized model)
    MPC.py             linear MPC with constraints
    bc_policy.py       neural policy loaded from a saved model
imitation/
    collect.py         runs the expert and records (state, force) pairs
    model.py           the network (PolicyNet)
    train.py           training with validation split by episode
    evaluate.py        success rate in closed loop
    shift_experiment.py  network trained on narrow data
    dagger.py          DAgger loop
scripts/
    compare.py         benchmark: tables and comparison plot
models/                trained networks (bc_lqr.pt, bc_narrow.pt, bc_dagger.pt)
docs/                  figures
data/                  datasets (not versioned, rebuilt by collect.py)
```

## Setup and usage

```
python -m venv .venv
.venv\Scripts\activate           # Windows (on macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Run a single simulation with animation (choose the controller in `simulator.py`):
```
python -m cartpole.simulator
```

Reproduce the imitation learning results:
```
python -m imitation.collect             # expert data -> data/expert_lqr.npz
python -m imitation.train               # network -> models/bc_lqr.pt, loss curve
python -m imitation.shift_experiment    # narrow-data network and comparison table
python -m imitation.dagger              # DAgger loop -> models/bc_dagger.pt, curve
```

Run the benchmark (the MPC makes it take several minutes; it needs the models above):
```
python -m scripts.compare
```

## Limitations

- Simulation only, with a perfect model and no sensor noise.
- The MPC is linear, so it shares the LQR's validity range near the upright position. The QP solver occasionally warns that its solution may be inaccurate; the MPC trajectories still match the LQR ones.
- Scenarios 1 to 3 are deterministic (one simulation each). Every learned policy comes from a single training run, and two trainings of the same narrow-data network differed by 5 points (0.34 and 0.39 at ±0.5 rad), so differences below that are not meaningful.
- The ±0.5 rad test angles lie in the range of the training data. Only ±0.8 rad tests extrapolation. DAgger rollouts start from ±0.5 rad only.
- The learned policies copy the LQR, so they cannot outperform it.

## Roadmap

- [x] Imitation learning: neural network copying the LQR, distribution shift and DAgger
- [ ] Reinforcement learning (PPO) in a Gym-style environment
- [ ] Robustness tests where the LQR is handicapped (wrong model parameters, delays, sensor noise)
- [ ] Swing-up from the hanging position, and comparison with RL
- [ ] Imitating the MPC under a tight rail constraint
