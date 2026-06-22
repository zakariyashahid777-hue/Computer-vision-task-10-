# 🐝 Particle Swarm Optimization (PSO) — Function Optimization & Object Localization

<p align="center">
  <img src="pso_ackley_animation.gif" alt="PSO Convergence Animation" width="700"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-2.x-013243?logo=numpy" />
  <img src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv" />
  <img src="https://img.shields.io/badge/Matplotlib-3.x-orange?logo=matplotlib" />
  <img src="https://img.shields.io/badge/License-MIT-green" />
</p>

---

## 📖 Overview

This project demonstrates **Particle Swarm Optimization (PSO)** — a population-based metaheuristic inspired by the flocking behavior of birds — applied to two practical problems:

| Script | Problem | Goal |
|---|---|---|
| `pso_ackley.py` | Mathematical Optimization | Minimize the **Ackley function** (a classic benchmark with many local minima) |
| `pso_image_matching.py` | Computer Vision | Localize a **template object** inside a larger scene image |

PSO works by maintaining a swarm of candidate solutions (particles). Each particle moves through the search space guided by:
- Its own best known position (**cognitive component**)
- The swarm's globally best known position (**social component**)

---

## ✨ Features

- ✅ Pure NumPy 2-D PSO implementation — no external optimizer libraries
- ✅ Animated 3-D GIF of particle convergence on the Ackley surface
- ✅ Static 2-D contour plot showing the full particle history across iterations
- ✅ Template matching using **Normalized Cross-Correlation (NCC)** as the fitness function
- ✅ Auto-generates synthetic test images if none are provided
- ✅ Fully headless (saves all outputs to file — no GUI required)

---

## 🖼️ Outputs

### PSO on the Ackley Function

The Ackley function is a well-known optimization benchmark with a global minimum at **(0, 0)** surrounded by many deceptive local minima.

**Static particle history (all 30 iterations overlaid):**

![PSO Static Plot](pso_ackley_static.png)

---

### PSO Object Localization

PSO searches the scene image pixel-by-pixel to find where the template best fits, maximizing the NCC score.

![PSO Result Panel](pso_result_panel.png)

---

## 📁 Project Structure

```
pso_demo/
├── pso_ackley.py            # PSO on the 2-D Ackley benchmark function
├── pso_image_matching.py    # PSO-based template localization using OpenCV
├── scene.jpg                # Input scene image (auto-generated if missing)
├── template.jpg             # Template patch to find (auto-generated if missing)
├── pso_ackley_static.png    # Output: 2-D contour with all particle positions
├── pso_ackley_animation.gif # Output: Animated 3-D convergence on Ackley surface
├── pso_result.jpg           # Output: Scene with bounding box drawn
└── pso_result_panel.png     # Output: Side-by-side result panel (3 subplots)
```

---

## ⚙️ PSO Hyperparameters

### `pso_ackley.py`

| Parameter | Value | Description |
|---|---|---|
| `num_particles` | 150 | Swarm size |
| `num_iterations` | 30 | Number of optimization steps |
| `w` | 0.5 | Inertia weight (momentum) |
| `c1` | 0.8 | Cognitive coefficient (self attraction) |
| `c2` | 0.9 | Social coefficient (swarm attraction) |
| `data_range` | (-5, 5) | Search space bounds |

### `pso_image_matching.py`

| Parameter | Value | Description |
|---|---|---|
| `num_particles` | 30 | Swarm size |
| `num_iterations` | 50 | Number of optimization steps |
| `w` | 0.5 | Inertia weight |
| `c1` | 1.5 | Cognitive coefficient |
| `c2` | 2.0 | Social coefficient |
| Fitness | NCC score | Normalized Cross-Correlation via `cv2.matchTemplate` |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip

### Installation

```bash
git clone https://github.com/your-username/pso-demo.git
cd pso-demo
pip install numpy matplotlib opencv-python pillow
```

### Run PSO on Ackley Function

```bash
python pso_ackley.py
```

**Expected output:**
```
[PSO] Optimising Ackley function …

  Iteration   1 | best fitness: 1.234567 | solution: [+1.2345, -0.9876]
  ...
  Iteration  30 | best fitness: 0.000001 | solution: [+0.0001, -0.0001]

[RESULT] Global best fitness : 0.00000142
[RESULT] Best solution       : x=0.000120, y=-0.000034
[RESULT] True minimum        : x=0.000000, y=0.000000  (Ackley = 0)

[INFO] Static plot saved → pso_ackley_static.png
[INFO] Animation saved  → pso_ackley_animation.gif
[DONE] Both outputs are ready in the pso_demo folder.
```

### Run PSO Object Localization

```bash
python pso_image_matching.py
```

**Expected output:**
```
[INFO] Synthetic images created.
[INFO] Template embedded at scene position x=250, y=180

[PSO] Starting optimisation …
  Iteration  10 | best score: 0.9923 | position: x=251, y=181
  ...
  Iteration  50 | best score: 1.0000 | position: x=250, y=180

[RESULT] Best match found at x=250, y=180  (score=1.0000)
[RESULT] True location      x=250, y=180
[RESULT] Localisation error : 0.00 px

[INFO] Result saved to pso_result.jpg
[INFO] Result panel saved to pso_result_panel.png
[DONE] PSO image matching complete!
```

---

## 🧠 How PSO Works

```
Initialize N particles randomly in the search space
For each iteration:
    For each particle i:
        Evaluate fitness(position_i)
        Update personal best (pBest_i)
        Update global best (gBest)
    
    For each particle i:
        velocity_i = w * velocity_i
                   + c1 * r1 * (pBest_i - position_i)   ← cognitive
                   + c2 * r2 * (gBest   - position_i)   ← social
        position_i = position_i + velocity_i
```

Where:
- **w** — inertia: how much of the old velocity is preserved
- **c1** — cognitive: how strongly a particle is attracted to its own best
- **c2** — social: how strongly a particle is attracted to the global best
- **r1, r2** — random values in [0, 1] for stochasticity

---

## 📚 References

- Kennedy, J. & Eberhart, R. (1995). *Particle Swarm Optimization.* Proceedings of IEEE International Conference on Neural Networks.
- [Ackley Function — Wikipedia](https://en.wikipedia.org/wiki/Ackley_function)
- [OpenCV matchTemplate Docs](https://docs.opencv.org/4.x/df/dfb/group__imgproc__object.html)

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<p align="center">Made with ❤️ using Python, NumPy, OpenCV & Matplotlib</p>
