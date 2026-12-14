# CartPole: classical control vs. learned policies

Balancing an inverted pendulum on a cart, built from scratch in Python: nonlinear dynamics derived with Lagrangian mechanics, three controllers (state feedback, LQR, MPC), and a benchmark that compares them on the same scenarios. Learned policies (imitation learning, RL) are the next step.

![Comparison of the three controllers](docs/comparison.png)

*Initial angle 0.2 rad. LQR and MPC overlap almost exactly; the hand-tuned controller oscillates.*

## Results

Pole 1 m long (3 kg), cart 1 kg, force limit 50 N, time step 0.02 s. An episode succeeds if, at the end, |theta| < 0.02 rad and |x| < 0.05 m.

**Scenario 1: initial angle 0.1 rad**

| Controller | Success | Settling time [s] | Max force [N] | Max cart excursion [m] | Time per call [ms] |
|---|---|---|---|---|---|
| State feedback (hand-tuned) | yes | 1.94 | 13.0 | 0.19 | 0.01 |
| LQR | yes | 2.16 | 12.7 | 0.19 | 0.02 |
| MPC | yes | 2.22 | 11.8 | 0.20 | 31.39 |

**Scenario 2: largest recovered initial angle** (tested every 0.1 rad)

| Controller | Max initial angle [rad] |
|---|---|
| State feedback (hand-tuned) | 0.30 |
| LQR | 0.70 |
| MPC | 0.70 |

**Scenario 3: rail limited to 0.5 m, initial angle 0.2 rad**

| Controller | Max cart excursion [m] | Rail respected |
|---|---|---|
| State feedback (hand-tuned) | 0.40 | yes |
| LQR | 0.38 | yes |
| MPC | 0.40 | yes |

**What this shows**
- LQR and MPC behave almost identically when no constraint is active. This is expected: with a quadratic cost and a terminal cost from the discrete Riccati equation, an unconstrained linear MPC reproduces the LQR law, which is also a check of the MPC implementation.
- The hand-tuned state feedback is competitive near the equilibrium but recovers only about half the initial angle of LQR and MPC.
- The MPC is roughly three orders of magnitude slower per call than the LQR (31 ms against 0.02 ms).
- In scenario 3 the 0.5 m rail was never reached, so the benchmark does not yet show the MPC's advantage with constraints. A tighter rail or a larger initial angle is needed for that.

## Model

State `s = [x, x_dot, theta, theta_dot]`, input `F` (horizontal force on the cart), `theta = 0` is upright.

| Parameter | Value |
|---|---|
| Cart mass | 1 kg |
| Pole mass | 3 kg (uniform rod) |
| Pole half-length `l` | 0.5 m |
| Pivot viscous damping | 0.2 N·m·s/rad |
| Force limit | 50 N |
| Time step | 0.02 s (explicit Euler) |

The equations of motion come from the Lagrangian `L = T - V`, with a generalized force `F` on `x` and the pivot damping torque on `theta`. Controllers are designed on the model linearized around the upright position (`ds/dt = A s + B u`) and tested on the full nonlinear simulation.

## Controllers

| Controller | Idea | File |
|---|---|---|
| State feedback | `F = Kx x + Kv x_dot + Kp theta + Kd theta_dot`, four gains tuned by hand | `controllers/pd.py` |
| LQR | gains from the algebraic Riccati equation, minimizing `∫ (s'Qs + u'Ru) dt` | `controllers/LQR.py` |
| MPC | linear MPC solved as a QP at every step (CVXPY): 50-step horizon, force and rail constraints, terminal cost from the discrete Riccati equation | `controllers/MPC.py` |

All controllers share the same interface, `force = controller(state)`, so the simulator and the benchmark can swap them freely.

## Project structure

```
cartpole/
    config.py          physical parameters, time step, limits
    dynamics.py        nonlinear equations of motion
    simulator.py       one simulation step and a demo run
    visualization.py   plots and animation
controllers/
    pd.py              hand-tuned state feedback
    LQR.py             LQR (also provides the linearized model)
    MPC.py             linear MPC with constraints
scripts/
    compare.py         benchmark: tables and comparison plot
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

Run the benchmark (the MPC makes it take a few minutes):
```
python -m scripts.compare
```

## Limitations

- Simulation only, with a perfect model and no sensor noise.
- Explicit Euler integration adds numerical energy at large angles; a higher-order integrator (RK4) would be more accurate.
- The MPC is linear, so it shares the LQR's validity range near the upright position.
- Results come from a single simulation per scenario (the system is deterministic).

## Roadmap

- [ ] Imitation learning: train a neural network (PyTorch) to copy the LQR/MPC, and study distribution shift
- [ ] Reinforcement learning (PPO) in a Gym-style environment
- [ ] Swing-up from the hanging position with a nonlinear MPC, and compare with RL
- [ ] Tighter constraints and sensor noise in the benchmark
