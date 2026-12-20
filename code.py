import hashlib
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


def derive_resistance(master_seed: bytes, block_idx: int, r_min: float = 18000.0, r_max: float = 22000.0) -> tuple[int, float]:
    """Menurunkan indeks tap digipot (8-bit) dan nilai resistansi (Ohm) dari seed + counter."""
    msg = master_seed + f":block:{block_idx}".encode("utf-8")
    digest = hashlib.sha256(msg).digest()
    tap = digest[0]  # 0..255 (potensiometer digital 8-bit)
    r_val = r_min + (tap / 255.0) * (r_max - r_min)
    return tap, r_val


def resistance_to_rho(r_val: float, r_min: float = 18000.0, r_max: float = 22000.0) -> float:
    """Memetakan resistansi digipot ke parameter rho sistem Lorenz pada rentang chaotic aman (24..32)."""
    norm = (r_val - r_min) / (r_max - r_min)
    return 24.0 + norm * 8.0


def lorenz_ode(t: float, state: np.ndarray, sigma: float, rho: float, beta: float) -> list[float]:
    x, y, z = state
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return [dx, dy, dz]


def simulate_blocks(
    master_seed: bytes,
    signal_t: np.ndarray,
    sensor_sig: np.ndarray,
    n_blocks: int = 8,
    sigma: float = 10.0,
    beta: float = 8.0 / 3.0,
    alpha: float = 0.08,
) -> dict:
    """Menjalankan simulasi chaotic masking per blok dengan perubahan parameter berbasis kunci."""
    total_samples = len(signal_t)
    block_size = total_samples // n_blocks
    usable_samples = block_size * n_blocks
    t_arr = signal_t[:usable_samples]
    s_arr = sensor_sig[:usable_samples]

    state = np.array([0.1, 0.0, 0.0], dtype=float)
    carrier_list = []
    tx_list = []
    rho_trace = np.zeros_like(t_arr)
    tap_log = []

    for b in range(n_blocks):
        tap, r_ohm = derive_resistance(master_seed, b)
        rho = resistance_to_rho(r_ohm)
        tap_log.append((b, tap, round(r_ohm, 1), round(rho, 3)))

        idx_start = b * block_size
        idx_end = (b + 1) * block_size
        t_seg = t_arr[idx_start:idx_end]
        s_seg = s_arr[idx_start:idx_end]

        # Skala waktu simulasi agar dinamika Lorenz cukup kaya per blok
        t_scaled = (t_seg - t_seg[0]) * 10.0
        sol = solve_ivp(
            fun=lambda tau, st: lorenz_ode(tau, st, sigma, rho, beta),
            t_span=(t_scaled[0], t_scaled[-1]),
            y0=state,
            t_eval=t_scaled,
            rtol=1e-7,
            atol=1e-9,
        )
        x_seg = sol.y[0]
        # Normalisasi carrier agar amplitudonya terkendali (~[-1, 1])
        c_seg = x_seg / (np.max(np.abs(x_seg)) + 1e-9)
        r_seg = c_seg + alpha * s_seg

        carrier_list.append(c_seg)
        tx_list.append(r_seg)
        rho_trace[idx_start:idx_end] = rho

        # Lanjutkan state akhir blok sebagai kondisi awal blok berikutnya
        state = sol.y[:, -1]

    return {
        "t": t_arr,
        "s": s_arr,
        "c": np.concatenate(carrier_list),
        "r": np.concatenate(tx_list),
        "rho_trace": rho_trace,
        "alpha": alpha,
        "tap_log": tap_log,
    }


def decrypt_signal(tx_signal: np.ndarray, carrier_est: np.ndarray, alpha: float) -> np.ndarray:
    """Memulihkan sinyal sensor dari sinyal terima r(t) = c(t) + alpha * s(t)."""
    return (tx_signal - carrier_est) / alpha


def compute_metrics(s_true: np.ndarray, s_hat: np.ndarray) -> tuple[float, float]:
    """Menghitung MSE dan SNR (dB)."""
    err = s_true - s_hat
    mse = float(np.mean(err ** 2))
    sig_pow = float(np.mean(s_true ** 2)) + 1e-12
    noise_pow = float(np.mean(err ** 2)) + 1e-12
    snr_db = 10.0 * np.log10(sig_pow / noise_pow)
    return mse, snr_db


if __name__ == "__main__":
    # 1. Buat sinyal informasi sensor sintetis
    t = np.linspace(0.0, 4.0, 4000)
    s = 0.7 * np.sin(2 * np.pi * 1.5 * t) + 0.3 * np.cos(2 * np.pi * 4.0 * t)

    # 2. Enkripsi dengan kunci benar
    key_benar = b"kunci-rahasia-riset-2026"
    key_salah = b"kunci-penyadak-salah-000"

    tx_data = simulate_blocks(key_benar, t, s, n_blocks=8, alpha=0.08)

    # 3. Dekripsi dengan kunci benar vs kunci salah
    rx_benar = simulate_blocks(key_benar, t, s, n_blocks=8, alpha=0.08)
    rx_salah = simulate_blocks(key_salah, t, s, n_blocks=8, alpha=0.08)

    s_hat_benar = decrypt_signal(tx_data["r"], rx_benar["c"], tx_data["alpha"])
    s_hat_salah = decrypt_signal(tx_data["r"], rx_salah["c"], tx_data["alpha"])

    mse_ok, snr_ok = compute_metrics(tx_data["s"], s_hat_benar)
    mse_bad, snr_bad = compute_metrics(tx_data["s"], s_hat_salah)

    print("Log Tap & Parameter per Blok (Kunci Benar):")
    for b, tap, r_ohm, rho in tx_data["tap_log"]:
        print(f"  Blok {b}: Tap={tap:3d} | R={r_ohm:7.1f} Ohm | rho={rho:6.3f}")

    print(f"\nDekripsi KUNCI BENAR -> MSE: {mse_ok:.6e} | SNR: {snr_ok:.2f} dB")
    print(f"Dekripsi KUNCI SALAH -> MSE: {mse_bad:.6e} | SNR: {snr_bad:.2f} dB")

    # 4. Visualisasi hasil
    fig, axs = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    axs[0].plot(tx_data["t"], tx_data["s"], color="tab:blue")
    axs[0].set_title("1. Sinyal Sensor Asli s(t)")

    axs[1].plot(tx_data["t"], tx_data["r"], color="tab:gray")
    axs[1].set_title("2. Sinyal Kanal Terenkripsi r(t) = c(t) + alpha*s(t)")

    axs[2].plot(tx_data["t"], s_hat_benar, color="tab:green", label="Kunci Benar")
    axs[2].set_title("3. Sinyal Hasil Dekripsi (Kunci Benar)")

    axs[3].plot(tx_data["t"], s_hat_salah, color="tab:red", label="Kunci Salah")
    axs[3].set_title("4. Sinyal Hasil Dekripsi (Kunci Salah)")
    axs[3].set_xlabel("Waktu (s)")

    plt.tight_layout()
    plt.show()
