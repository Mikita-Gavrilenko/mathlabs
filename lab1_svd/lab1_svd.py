from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def load_image_matrix(path: str, size: int = 500) -> tuple[np.ndarray, str]:
    candidates = [Path(path), Path(__file__).resolve().parent / path]
    for p in candidates:
        if p.exists():
            img = Image.open(p).convert("L")
            return np.asarray(img, dtype=np.float64), p.name

    print(f"Warning: '{path}' not found, using high-rank synthetic image.")
    y, x = np.mgrid[-3:3:complex(0, size), -3:3:complex(0, size)]
    r = np.hypot(x, y)

    # Non-separable geometry: radial rings + disk + rotated square
    synth = 128 + 60 * np.cos(8 * r) * np.exp(-r / 3) * np.cosh(5 * r)
    synth[r < 1.6] += 55
    synth[(np.abs(x + y) < 1.2) & (np.abs(x - y) < 1.2)] -= 90
    return np.clip(synth, 0, 255), "synthetic (high-rank)"

def svd_approx(U: np.ndarray, s: np.ndarray, Vt: np.ndarray, k: int) -> np.ndarray:
    return (U[:, :k] * s[:k]) @ Vt[:k, :]


# 1. Загрузка и экономное SVD
A, title = load_image_matrix("image.jpg")
m, n = A.shape
U, s, Vt = np.linalg.svd(A, full_matrices=False)

# 2. Численная проверка теоремы Эккарта — Янга — Мирского
k_check = min(30, len(s) - 1)
A_k = svd_approx(U, s, Vt, k_check)

err_fro_num = np.linalg.norm(A - A_k, ord="fro")
err_fro_th = np.sqrt(np.sum(s[k_check:] ** 2))
err_spec_num = np.linalg.norm(A - A_k, ord=2)
err_spec_th = s[k_check]

print(f"Матрица: {title}, размер {m}x{n}")
print(f"Frobenius |num - th|: {abs(err_fro_num - err_fro_th):.2e}")
print(f"Spectral  |num - th|: {abs(err_spec_num - err_spec_th):.2e}")

# 3. Визуальное сравнение приближений разного ранга
ks = [5, 20, 50, 100]
vmin, vmax = A.min(), A.max()
fig, axes = plt.subplots(1, len(ks) + 1, figsize=(16, 4))
axes[0].imshow(A, cmap="gray", vmin=vmin, vmax=vmax)
axes[0].set_title("Оригинал")
axes[0].axis("off")

for ax, k in zip(axes[1:], ks):
    k_eff = min(k, len(s))
    ratio = k_eff * (m + n + 1) / (m * n)
    ax.imshow(svd_approx(U, s, Vt, k_eff), cmap="gray", vmin=vmin, vmax=vmax)
    ax.set_title(f"k={k_eff}\n({ratio:.1%} памяти)")
    ax.axis("off")

plt.tight_layout()
plt.show()

# 4. Сравнение спектров: картинка vs шахматная доска vs белый шум
sz = min(m, n)
idx = np.arange(sz) // max(1, sz // 20)
chess = ((idx[:, None] + idx[None, :]) % 2).astype(np.float64) * 255.0
noise = np.random.default_rng(42).uniform(0, 255, size=(sz, sz))

s_chess = np.linalg.svd(chess, compute_uv=False)
s_noise = np.linalg.svd(noise, compute_uv=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

for name, sv in [(title, s), ("Шахматная доска", s_chess), ("Белый шум", s_noise)]:
    ax1.semilogy(np.maximum(sv / sv[0], 1e-16), label=name)
    tail_sq = np.append(np.cumsum(sv[::-1] ** 2)[::-1], 0.0)
    rel_err = np.sqrt(tail_sq / np.sum(sv**2))
    ax2.plot(rel_err, label=name)

ax1.set_title("Нормированный спектр σ_i / σ_1")
ax1.set_xlabel("Индекс i")
ax1.set_ylabel("σ_i / σ_1 (лог. шкала)")
ax1.grid(True)
ax1.legend()

ax2.set_title("Относительная ошибка по Фробениусу")
ax2.set_xlabel("Ранг k")
ax2.set_ylabel("||A - A_k||_F / ||A||_F")
ax2.grid(True)
ax2.legend()

plt.tight_layout()
plt.show()