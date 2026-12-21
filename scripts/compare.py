import time
import numpy as np
import matplotlib.pyplot as plt

from cartpole import config
from cartpole.simulator import step_RK4 as step   # même intégrateur que evaluate
from controllers.bc_policy import BCPolicy
from controllers.rl_policy import RLPolicy
from imitation.evaluate import evaluate
from controllers.pd import PD
from controllers.LQR import LQR
from controllers.MPC import MPC

dt = config.DT


def run(controller, theta0, T=10.0):
    """Simulate one episode and return the trajectory and some measurements."""
    state = np.array([0.0, 0.0, theta0, 0.0])
    states, forces, call_times = [], [], []
    fell = False

    for _ in range(int(T / dt)):
        t_start = time.perf_counter()
        action = controller(state)                      # the controller chooses a force
        call_times.append(time.perf_counter() - t_start)

        state = step(state, action)                     # the simulator applies it
        states.append(state)
        forces.append(action)

        # the run is lost if the pole falls or if the numbers explode
        if not np.all(np.isfinite(state)) or abs(state[2]) > 1.5 or abs(state[0]) > 50:
            fell = True
            break

    return {"states": np.array(states), "forces": np.array(forces),
            "call_times": np.array(call_times), "fell": fell}


def success(result, tol_theta=0.02, tol_x=0.05):
    """True if the pole is upright and the cart is back near 0 at the end."""
    if result["fell"]:
        return False
    last = result["states"][-1]
    return abs(last[2]) < tol_theta and abs(last[0]) < tol_x


def settling_time(result, tol_theta=0.02, tol_x=0.05):
    """Last instant at which theta or x is still outside the tolerance."""
    s = result["states"]
    not_settled = (np.abs(s[:, 2]) > tol_theta) | (np.abs(s[:, 0]) > tol_x)
    idx = np.where(not_settled)[0]
    if len(idx) == 0:
        return 0.0
    return (idx[-1] + 1) * dt


def scenario_small_angle(controllers, theta0=0.1):
    print(f"\n=== Scenario 1: theta0 = {theta0} rad ===")
    print(f"{'controller':<12}{'success':<10}{'settling [s]':<14}"
          f"{'max |F| [N]':<14}{'max |x| [m]':<14}{'time/call [ms]':<14}")
    for name, controller in controllers.items():
        r = run(controller, theta0)
        ok = success(r)
        t_settle = f"{settling_time(r):.2f}" if ok else "-"
        print(f"{name:<12}{str(ok):<10}{t_settle:<14}"
              f"{np.abs(r['forces']).max():<14.1f}"
              f"{np.abs(r['states'][:, 0]).max():<14.2f}"
              f"{1000 * r['call_times'].mean():<14.2f}")


def scenario_max_angle(controllers, angles=np.arange(0.1, 0.81, 0.1)):
    print("\n=== Scenario 2: largest recovered initial angle ===")
    for name, controller in controllers.items():
        best = 0.0
        for theta0 in angles:
            if success(run(controller, theta0, T=8.0)):
                best = theta0
            else:
                break                                   # stop at the first failure
        print(f"{name:<12} max theta0 = {best:.2f} rad")


def plot_comparison(controllers, theta0=0.2):
    fig, (ax_x, ax_theta, ax_force) = plt.subplots(3, 1, sharex=True)
    for name, controller in controllers.items():
        r = run(controller, theta0)
        t = np.arange(len(r["states"])) * dt
        ax_x.plot(t, r["states"][:, 0], label=name)
        ax_theta.plot(t, r["states"][:, 2], label=name)
        ax_force.plot(t, r["forces"], label=name)
    ax_x.set_ylabel("x [m]")
    ax_theta.set_ylabel("theta [rad]")
    ax_force.set_ylabel("force [N]")
    ax_force.set_xlabel("time [s]")
    ax_x.legend()
    fig.savefig("docs/comparison.png", dpi=150)


def scenario_short_rail(theta0=0.2, x_max=0.5):
    print(f"\n=== Scenario 3: short rail |x| <= {x_max} m, theta0 = {theta0} rad ===")
    config.X_MAX = x_max                                # MPC reads this when it is built
    controllers = {"PD": PD, "LQR": LQR(), "MPC": MPC()}
    for name, controller in controllers.items():
        r = run(controller, theta0)
        max_x = np.abs(r["states"][:, 0]).max()
        verdict = "rail respected" if max_x <= x_max + 1e-3 else "rail VIOLATED"
        print(f"{name:<12} max |x| = {max_x:.2f} m -> {verdict}")

def scenario_success_rate(controllers, theta_maxs=(0.5, 0.8), n=300):
    print("\n=== Scenario 4: success rate, random initial angle in +-theta_max ===")
    header = f"{'controller':<12}"
    for t in theta_maxs:
        header += f"+-{t:<8}"
    print(header)
    for name, controller in controllers.items():
        line = f"{name:<12}"
        for t in theta_maxs:
            line += f"{evaluate(controller, n=n, theta_max=t):<10.2f}"
        print(line)

if __name__ == "__main__":
    controllers = {"PD": PD, "LQR": LQR(), "MPC": MPC(),
               "BC": BCPolicy("models/bc_lqr.pt"),
               "DAgger": BCPolicy("models/bc_dagger.pt"),
               "PPO": RLPolicy("models/ppo_balance")}

    # warm-up: the first MPC call is slow (cvxpy compiles the problem)
    for controller in controllers.values():
        controller(np.array([0.0, 0.0, 0.1, 0.0]))

    scenario_small_angle(controllers)
    scenario_max_angle(controllers)
    scenario_success_rate({k: v for k, v in controllers.items() if k != "MPC"})
    plot_comparison(controllers)
    scenario_short_rail()
    plt.show()