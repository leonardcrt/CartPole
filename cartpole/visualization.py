import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle
from cartpole import config


def plot_states(states):
    """Plot x(t) and theta(t). states is a numpy array of shape (N, 4)."""
    time = np.arange(len(states)) * config.DT

    fig, (ax_x, ax_theta) = plt.subplots(2, 1, sharex=True)
    ax_x.plot(time, states[:, 0])
    ax_x.set_ylabel("x [m]")
    ax_theta.plot(time, states[:, 2])
    ax_theta.set_ylabel("theta [rad]")
    ax_theta.set_xlabel("time [s]")


def animate(states):
    """Animate the cart and the pole. Returns the animation object."""
    pole_length = 2 * config.L          # config.L is the half-length
    cart_width, cart_height = 0.4, 0.2

    fig, ax = plt.subplots()
    ax.set_aspect("equal")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-1.5, 1.5)
    ax.axhline(0, color="gray")         # the rail

    cart = Rectangle((0, 0), cart_width, cart_height)
    ax.add_patch(cart)
    pole, = ax.plot([], [], linewidth=4)

    def update(frame):
        x = states[frame, 0]
        theta = states[frame, 2]
        cart.set_xy((x - cart_width / 2, -cart_height / 2))
        x_tip = x + pole_length * np.sin(theta)
        y_tip = pole_length * np.cos(theta)
        pole.set_data([x, x_tip], [0, y_tip])
        return cart, pole

    return FuncAnimation(fig, update, frames=len(states), interval=config.DT * 1000, blit=False)