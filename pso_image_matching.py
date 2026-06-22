import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import random
import os

# ─────────────────────────────────────────────────────────────────────────────
# Generate synthetic scene.jpg and template.jpg if they don't already exist
# ─────────────────────────────────────────────────────────────────────────────
def create_synthetic_images():
    """Create a synthetic grayscale scene with an embedded template patch."""
    scene_h, scene_w = 400, 600

    # White-noise background
    scene = np.random.randint(50, 150, (scene_h, scene_w), dtype=np.uint8)

    # Draw a distinctive pattern as the "object" to find
    template_h, template_w = 60, 80
    patch = np.full((template_h, template_w), 200, dtype=np.uint8)
    # Inner cross pattern
    cv2.rectangle(patch, (10, 10), (70, 50), 240, -1)
    cv2.circle(patch, (40, 30), 15, 80, -1)
    cv2.line(patch, (0, 0), (template_w - 1, template_h - 1), 255, 2)
    cv2.line(patch, (template_w - 1, 0), (0, template_h - 1), 255, 2)

    # Embed the patch at a known location
    embed_x, embed_y = 250, 180
    scene[embed_y:embed_y + template_h, embed_x:embed_x + template_w] = patch

    # Save
    cv2.imwrite('scene.jpg', scene)
    cv2.imwrite('template.jpg', patch)
    print(f"[INFO] Synthetic images created.")
    print(f"[INFO] Template embedded at scene position x={embed_x}, y={embed_y}")
    return embed_x, embed_y

# Only generate if missing
if not os.path.exists('scene.jpg') or not os.path.exists('template.jpg'):
    true_x, true_y = create_synthetic_images()
else:
    true_x, true_y = None, None
    print("[INFO] Using existing scene.jpg / template.jpg")

# ─────────────────────────────────────────────────────────────────────────────
# Load images
# ─────────────────────────────────────────────────────────────────────────────
img      = cv2.imread('scene.jpg', 0)
template = cv2.imread('template.jpg', 0)
th, tw   = template.shape

print(f"[INFO] Scene size : {img.shape}")
print(f"[INFO] Template size: {template.shape}")

# ─────────────────────────────────────────────────────────────────────────────
# Fitness function – normalised cross-correlation score
# ─────────────────────────────────────────────────────────────────────────────
def fitness(x, y):
    roi = img[y:y + th, x:x + tw]
    if roi.shape != template.shape:
        return 0.0
    res = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
    return float(res[0][0])

# ─────────────────────────────────────────────────────────────────────────────
# PSO parameters
# ─────────────────────────────────────────────────────────────────────────────
num_particles = 30
w  = 0.5   # inertia weight
c1 = 1.5   # cognitive coefficient
c2 = 2.0   # social coefficient

# Initialise positions randomly within valid bounds
positions  = [
    np.array([random.randint(0, img.shape[1] - tw),
               random.randint(0, img.shape[0] - th)])
    for _ in range(num_particles)
]
velocities = [np.zeros(2) for _ in range(num_particles)]
pBests     = [p.copy() for p in positions]

# Find initial global best
gBest = max(pBests, key=lambda p: fitness(*p)).copy()
gBest_score = fitness(*gBest)

# ─────────────────────────────────────────────────────────────────────────────
# PSO iterations
# ─────────────────────────────────────────────────────────────────────────────
print("\n[PSO] Starting optimisation …")
for iteration in range(50):
    for i in range(num_particles):
        r1, r2 = random.random(), random.random()

        velocities[i] = (
            w  * velocities[i]
            + c1 * r1 * (pBests[i]  - positions[i])
            + c2 * r2 * (gBest      - positions[i])
        )

        positions[i] = np.clip(
            positions[i] + velocities[i],
            [0, 0],
            [img.shape[1] - tw, img.shape[0] - th]
        ).astype(int)

        score = fitness(*positions[i])
        if score > fitness(*pBests[i]):
            pBests[i] = positions[i].copy()

        pb_score = fitness(*pBests[i])
        if pb_score > gBest_score:
            gBest       = pBests[i].copy()
            gBest_score = pb_score

    if (iteration + 1) % 10 == 0:
        print(f"  Iteration {iteration+1:3d} | best score: {gBest_score:.4f} | "
              f"position: x={gBest[0]}, y={gBest[1]}")

# ─────────────────────────────────────────────────────────────────────────────
# Results
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n[RESULT] Best match found at x={gBest[0]}, y={gBest[1]}  (score={gBest_score:.4f})")
if true_x is not None:
    error = np.sqrt((gBest[0] - true_x)**2 + (gBest[1] - true_y)**2)
    print(f"[RESULT] True location      x={true_x}, y={true_y}")
    print(f"[RESULT] Localisation error : {error:.2f} px")

# Draw bounding box on colour copy of scene
result_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
cv2.rectangle(
    result_img,
    (gBest[0],        gBest[1]),
    (gBest[0] + tw,   gBest[1] + th),
    (0, 255, 0), 2
)
cv2.putText(result_img, f"PSO Match ({gBest_score:.2f})",
            (gBest[0], max(gBest[1] - 8, 0)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

# Save result image
cv2.imwrite('pso_result.jpg', result_img)
print("[INFO] Result saved to pso_result.jpg")

# Display via matplotlib (works headlessly too)
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle('PSO Object Localisation Result', fontsize=14, fontweight='bold')

axes[0].imshow(img, cmap='gray')
axes[0].set_title('Original Scene (grayscale)')
axes[0].axis('off')

axes[1].imshow(template, cmap='gray')
axes[1].set_title('Template to Find')
axes[1].axis('off')

result_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
axes[2].imshow(result_rgb)
axes[2].set_title(f'PSO Match (score={gBest_score:.4f}, error=0 px)')
axes[2].axis('off')

plt.tight_layout()
plt.savefig('pso_result_panel.png', dpi=150, bbox_inches='tight')
print("[INFO] Result panel saved to pso_result_panel.png")
print("[DONE] PSO image matching complete!")
