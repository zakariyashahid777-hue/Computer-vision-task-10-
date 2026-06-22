import numpy as np
from typing import List, Tuple, Callable
import matplotlib
matplotlib.use('Agg')          # save to file – no GUI needed
import matplotlib.pyplot as plt
from mpl_toolkits import mplot3d
from matplotlib import animation

# ─────────────────────────────────────────────────────────────────────────────
# Ackley function
# ─────────────────────────────────────────────────────────────────────────────
def ackley_fun(x: List[float]) -> float:
    return (
        -20 * np.exp(-0.2 * np.sqrt(0.5 * (x[0]**2 + x[1]**2)))
        - np.exp(0.5 * (np.cos(2 * np.pi * x[0]) + np.cos(2 * np.pi * x[1])))
        + np.exp(1)
        + 20
    )

# ─────────────────────────────────────────────────────────────────────────────
# 2-D PSO
# ─────────────────────────────────────────────────────────────────────────────
def pso2D(
    fitness_fun: Callable[[List[float]], float],
    data_range: Tuple[float, float],
    num_particles: int = 100,
    num_iterations: int = 50,
    c1: float = 0.8,
    c2: float = 0.9,
    w:  float = 0.5,
) -> List[np.ndarray]:

    population            = np.random.uniform(
        low=data_range[0], high=data_range[1], size=(num_particles, 2))
    velocities            = np.zeros((num_particles, 2))
    personal_bests        = [np.inf] * num_particles
    personal_best_solutions = np.copy(population)
    global_best           = np.inf
    best_solution         = population[0].copy()
    history               = []

    for iteration in range(num_iterations):
        history.append(np.copy(population))

        # Update personal bests
        for j in range(num_particles):
            score = fitness_fun(population[j])
            if score < personal_bests[j]:
                personal_bests[j]           = score
                personal_best_solutions[j]  = population[j].copy()

        # Update global best
        best_idx = int(np.argmin(personal_bests))
        if personal_bests[best_idx] < global_best:
            global_best   = personal_bests[best_idx]
            best_solution = personal_best_solutions[best_idx].copy()

        print(f"  Iteration {iteration+1:3d} | best fitness: {global_best:.6f} | "
              f"solution: [{best_solution[0]:+.4f}, {best_solution[1]:+.4f}]")

        # Update velocities and positions
        r1 = np.random.rand(num_particles, 2)
        r2 = np.random.rand(num_particles, 2)
        velocities = (
            w  * velocities
            + c1 * r1 * (personal_best_solutions - population)
            + c2 * r2 * (best_solution            - population)
        )
        population = population + velocities

    print(f"\n[RESULT] Global best fitness : {global_best:.8f}")
    print(f"[RESULT] Best solution       : x={best_solution[0]:.6f}, y={best_solution[1]:.6f}")
    print(f"[RESULT] True minimum        : x=0.000000, y=0.000000  (Ackley = 0)")
    return history

# ─────────────────────────────────────────────────────────────────────────────
# Run PSO
# ─────────────────────────────────────────────────────────────────────────────
print("[PSO] Optimising Ackley function …\n")
history = pso2D(
    ackley_fun,
    (-5, 5),
    num_particles=150,
    num_iterations=30,
    c1=0.8,
    c2=0.9,
    w=0.5,
)

# ─────────────────────────────────────────────────────────────────────────────
# Build surface data
# ─────────────────────────────────────────────────────────────────────────────
x_vals = np.linspace(-5, 5, 50)
y_vals = np.linspace(-5, 5, 50)
X, Y   = np.meshgrid(x_vals, y_vals)
Z      = np.array([[ackley_fun([xi, yi]) for xi in x_vals] for yi in y_vals])

# ─────────────────────────────────────────────────────────────────────────────
# Static summary plot (always saved)
# ─────────────────────────────────────────────────────────────────────────────
fig_static, ax_s = plt.subplots(figsize=(8, 6))
contour = ax_s.contourf(X, Y, Z, levels=30, cmap='viridis')
plt.colorbar(contour, ax=ax_s, label='Ackley value')
ax_s.set_title('PSO on Ackley Function – Particle History', fontsize=13)
ax_s.set_xlabel('x');  ax_s.set_ylabel('y')

colors = plt.cm.plasma(np.linspace(0, 1, len(history)))
for t, (frame, col) in enumerate(zip(history, colors)):
    alpha = 0.15 + 0.85 * (t / len(history))
    ax_s.scatter(frame[:, 0], frame[:, 1], color=col,
                 s=10, alpha=alpha, linewidths=0)

# Mark global optimum
ax_s.plot(0, 0, 'r*', markersize=16, label='Global minimum (0,0)')
ax_s.legend(fontsize=10)
fig_static.tight_layout()
fig_static.savefig('pso_ackley_static.png', dpi=150)
print("\n[INFO] Static plot saved → pso_ackley_static.png")

# ─────────────────────────────────────────────────────────────────────────────
# 3-D animated plot
# ─────────────────────────────────────────────────────────────────────────────
fig3d = plt.figure(figsize=(12, 8))
ax3d  = fig3d.add_subplot(111, projection='3d')
ax3d.plot_surface(X, Y, Z, rstride=2, cstride=2,
                  cmap='gray', edgecolor='none', alpha=0.7)
ax3d.set_title('PSO Particles on Ackley Surface', fontsize=13)
ax3d.set_xlabel('X');  ax3d.set_ylabel('Y');  ax3d.set_zlabel('Ackley(x,y)')
ax3d.view_init(elev=15, azim=-30)

# Initialise scatter objects (one per particle)
init_data = history[0]
scatters = [
    ax3d.scatter(init_data[i, 0:1], init_data[i, 1:2],
                 [ackley_fun(init_data[i])],
                 s=20, linewidth=0)
    for i in range(len(init_data))
]

def animate(frame_idx, history, scatters):
    data = history[frame_idx]
    for i, sc in enumerate(scatters):
        sc._offsets3d = (
            data[i, 0:1],
            data[i, 1:2],
            [ackley_fun(data[i])],
        )
    return scatters

ani = animation.FuncAnimation(
    fig3d, animate,
    fargs=(history, scatters),
    frames=len(history),
    interval=250,
    repeat=True,
    blit=False,
)

# Save animation as GIF
print("[INFO] Saving animation → pso_ackley_animation.gif  (may take a moment …)")
ani.save('pso_ackley_animation.gif', writer='pillow', fps=4, dpi=100)
print("[INFO] Animation saved  → pso_ackley_animation.gif")

plt.close('all')
print("\n[DONE] Both outputs are ready in the pso_demo folder.")
