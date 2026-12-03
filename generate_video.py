import os
import imageio_ffmpeg
import matplotlib as mpl
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

# Trỏ trực tiếp tới bộ mã hóa FFmpeg để xuất MP4 chuẩn H.264 không lỗi PATH
mpl.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()


def create_clt_video(output_path: str = "static/video/clt_simulation.mp4"):
  os.makedirs(os.path.dirname(output_path), exist_ok=True)

  np.random.seed(42)
  num_simulations = 5000  # Số lần lặp lấy mẫu cho mỗi mức n
  mu, sigma = 1.0, 1.0  # Kỳ vọng và độ lệch chuẩn của Exp(1)

  # Danh sách kích thước mẫu n (lặp các giá trị đầu để dễ quan sát sự biến đổi)
  n_values = (
      [1] * 8
      + [2] * 6
      + [3] * 6
      + [5] * 6
      + [10] * 6
      + [15] * 6
      + [20] * 6
      + [30] * 8
      + [50] * 8
      + [100] * 10
  )

  fig, (ax_pop, ax_clt) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=120)
  fig.patch.set_facecolor("#ffffff")

  # Biểu đồ trái: Phân phối gốc Exp(1) cố định
  pop_data = np.random.exponential(scale=1.0, size=20000)
  x_pop = np.linspace(0, 6, 300)
  ax_pop.hist(
      pop_data,
      bins=45,
      density=True,
      color="#93c5fd",
      edgecolor="#2563eb",
      alpha=0.75,
  )
  ax_pop.plot(
      x_pop,
      np.exp(-x_pop),
      color="#1e3a8a",
      linewidth=2,
      label="Mật độ Exp(1)",
  )
  ax_pop.set_title(
      "Phân phối gốc: Mũ Exp(1)\n(Lệch phải mạnh, μ = 1, σ = 1)",
      fontsize=11,
      fontweight="bold",
  )
  ax_pop.set_xlabel("Giá trị X")
  ax_pop.set_ylabel("Mật độ xác suất")
  ax_pop.set_xlim(0, 6)
  ax_pop.grid(alpha=0.25, linestyle="--")
  ax_pop.legend(loc="upper right")

  # Khởi tạo biểu đồ phải: Phân phối trung bình mẫu
  x_norm = np.linspace(0.0, 2.5, 400)

  def update(frame_idx):
    n = n_values[frame_idx]
    ax_clt.clear()

    # Lấy num_simulations mẫu, mỗi mẫu có kích thước n
    samples = np.random.exponential(scale=1.0, size=(num_simulations, n))
    sample_means = samples.mean(axis=1)

    # Vẽ histogram của trung bình mẫu
    ax_clt.hist(
        sample_means,
        bins=40,
        range=(0.0, 2.5),
        density=True,
        color="#38bdf8",
        edgecolor="#0369a1",
        alpha=0.75,
        label="Histogram trung bình mẫu",
    )

    # Vẽ đường cong phân phối chuẩn lý thuyết N(mu, sigma^2 / n)
    se = sigma / np.sqrt(n)
    normal_pdf = (1.0 / (se * np.sqrt(2 * np.pi))) * np.exp(
        -0.5 * ((x_norm - mu) / se) ** 2
    )
    ax_clt.plot(
        x_norm,
        normal_pdf,
        color="#dc2626",
        linewidth=2.2,
        linestyle="--",
        label=f"Chuẩn N(1, 1/{n})",
    )

    ax_clt.axvline(mu, color="#0f172a", linestyle=":", linewidth=1.2)
    ax_clt.set_title(
        f"Phân phối trung bình mẫu X̄ₙ với n = {n}\n(Số lần mô phỏng: {num_simulations:,})",
        fontsize=11,
        fontweight="bold",
    )
    ax_clt.set_xlabel("Trung bình mẫu X̄ₙ")
    ax_clt.set_xlim(0.0, 2.5)
    ax_clt.set_ylim(0, 4.3)
    ax_clt.grid(alpha=0.25, linestyle="--")
    ax_clt.legend(loc="upper right")

  plt.tight_layout()

  ani = animation.FuncAnimation(
      fig, update, frames=len(n_values), interval=120, repeat=False
  )
  writer = animation.FFMpegWriter(
      fps=10,
      codec="libx264",
      extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
  )
  ani.save(output_path, writer=writer)
  plt.close(fig)
  print(f"Đã xuất video thành công tại: {output_path}")


if __name__ == "__main__":
  create_clt_video()