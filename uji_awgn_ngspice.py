import hashlib
import subprocess
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


def derive_params(
    master_seed: bytes,
    block_idx: int,
    r_min: float = 18000.0,
    r_max: float = 22000.0,
) -> tuple[int, float, float]:
    msg = master_seed + f":block:{block_idx}".encode("utf-8")
    digest = hashlib.sha256(msg).digest()
    tap = digest[0]
    norm = tap / 255.0
    r_ohm = r_min + norm * (r_max - r_min)
    rho = 24.0 + norm * 8.0
    return tap, r_ohm, rho


def lorenz_ode(
    t: float,
    state: np.ndarray,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8.0 / 3.0,
) -> list[float]:
    x, y, z = state
    return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]


def generate_chaotic_carrier(
    master_seed: bytes,
    t_arr: np.ndarray,
    n_blocks: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int, float, float]]]:
    total = len(t_arr)
    block_size = total // n_blocks
    t_use = t_arr[: block_size * n_blocks]

    state = np.array([0.1, 0.0, 0.0], dtype=float)
    carrier_list, rf_list, log = [], [], []

    for b in range(n_blocks):
        tap, r_ohm, rho = derive_params(master_seed, b)
        log.append((b, tap, r_ohm, rho))

        idx0, idx1 = b * block_size, (b + 1) * block_size
        t_seg = t_use[idx0:idx1]
        t_scaled = (t_seg - t_seg[0]) * 10.0

        sol = solve_ivp(
            fun=lambda tau, st: lorenz_ode(tau, st, rho=rho),
            t_span=(t_scaled[0], t_scaled[-1]),
            y0=state,
            t_eval=t_scaled,
            rtol=1e-7,
            atol=1e-9,
        )
        x_seg = sol.y[0]
        c_seg = x_seg / (np.max(np.abs(x_seg)) + 1e-9)
        carrier_list.append(c_seg)
        rf_list.append(np.full_like(t_seg, r_ohm))
        state = sol.y[:, -1]

    return t_use, np.concatenate(carrier_list), np.concatenate(rf_list), log


def format_pwl_pairs(t_arr: np.ndarray, v_arr: np.ndarray, max_points: int = 250) -> str:
    if len(t_arr) > max_points:
        idx = np.linspace(0, len(t_arr) - 1, max_points, dtype=int)
        t_sub, v_sub = t_arr[idx], v_arr[idx]
    else:
        t_sub, v_sub = t_arr, v_arr
    t_sub = t_sub.copy()
    t_sub[0] = 0.0
    return " ".join(f"{float(t):.6f} {float(v):.6f}" for t, v in zip(t_sub, v_sub))


def run_ngspice_pwl_segment(
    seg_idx: int,
    t_seg: np.ndarray,
    vc_seg: np.ndarray,
    vs_seg: np.ndarray,
    rf_ohm: float,
    ngspice_exe: str,
    r1_ohm: float = 20000.0,
    r2_ohm: float = 250000.0,
) -> np.ndarray:
    t_local = t_seg - t_seg[0]
    dur = float(t_local[-1])
    step = float(t_local[1] - t_local[0])

    pwl_c_str = format_pwl_pairs(t_local, vc_seg)
    pwl_s_str = format_pwl_pairs(t_local, vs_seg)

    work_dir = Path(__file__).resolve().parent
    netlist_name = f"awgn_seg_{seg_idx}.cir"
    out_name = f"awgn_seg_{seg_idx}.txt"
    netlist_path = work_dir / netlist_name

    netlist = (
        f"* Chaotic Masking Summing Amplifier (Uji AWGN)\n"
        f"V_c in_c 0 PWL ( {pwl_c_str} )\n"
        f"V_s in_s 0 PWL ( {pwl_s_str} )\n\n"
        f"R1 in_c n_inv {r1_ohm}\n"
        f"R2 in_s n_inv {r2_ohm}\n"
        f"Rf n_inv vout {rf_ohm:.2f}\n\n"
        f"E_op  vout_raw 0 VALUE={{ -100000 * V(n_inv) }}\n"
        f"B_sat vout     0 V={{ max(-12, min(12, V(vout_raw))) }}\n\n"
        f".tran {step:.6f} {dur:.6f}\n"
        f".control\n"
        f"run\n"
        f"wrdata {out_name} v(vout)\n"
        f".endc\n"
        f".end\n"
    )
    netlist_path.write_text(netlist, encoding="utf-8")

    result = subprocess.run(
        [ngspice_exe, "-b", netlist_name],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ngspice gagal pada segmen {seg_idx}:\n{result.stderr}\n{result.stdout}")

    raw = np.loadtxt(work_dir / out_name)
    return np.interp(t_local, raw[:, 0], raw[:, 1])


def add_awgn(signal: np.ndarray, snr_kanal_db: float, rng: np.random.Generator) -> np.ndarray:
    """Menambahkan derau AWGN pada sinyal kanal sesuai target SNR kanal (dB)."""
    sig_power = float(np.mean(signal ** 2)) + 1e-12
    snr_linear = 10.0 ** (snr_kanal_db / 10.0)
    noise_power = sig_power / snr_linear
    noise = rng.normal(0.0, np.sqrt(noise_power), size=signal.shape)
    return signal + noise


def compute_metrics(s_true: np.ndarray, s_hat: np.ndarray) -> tuple[float, float, float]:
    err = s_true - s_hat
    mse = float(np.mean(err ** 2))
    sig_pow = float(np.mean(s_true ** 2)) + 1e-12
    snr_db = 10.0 * np.log10(sig_pow / (mse + 1e-12))
    corr = float(np.corrcoef(s_true, s_hat)[0, 1])
    return mse, snr_db, corr


if __name__ == "__main__":
    ngspice_exe = r"C:\Users\TUF\Downloads\op-amp\Spice64\bin\ngspice_con.exe"
    r1_ohm = 20000.0
    r2_ohm = 250000.0

    t_base = np.linspace(0.0, 2.0, 1000)
    s_base = 0.7 * np.sin(2 * np.pi * 2.0 * t_base) + 0.3 * np.cos(2 * np.pi * 5.0 * t_base)

    key_benar = b"kunci-rahasia-riset-2026"
    key_salah = b"kunci-penyadak-salah-000"

    n_blocks = 4
    t_use, c_tx, rf_tx, log_tx = generate_chaotic_carrier(key_benar, t_base, n_blocks=n_blocks)
    s_use = s_base[: len(t_use)]
    block_size = len(t_use) // n_blocks

    print("Menjalankan enkripsi di ngspice...")
    vout_tx_list = []
    for b in range(n_blocks):
        idx0, idx1 = b * block_size, (b + 1) * block_size
        vout_seg = run_ngspice_pwl_segment(
            seg_idx=b,
            t_seg=t_use[idx0:idx1],
            vc_seg=c_tx[idx0:idx1],
            vs_seg=s_use[idx0:idx1],
            rf_ohm=log_tx[b][2],
            ngspice_exe=ngspice_exe,
            r1_ohm=r1_ohm,
            r2_ohm=r2_ohm,
        )
        vout_tx_list.append(vout_seg)

    vout_clean = np.concatenate(vout_tx_list)
    _, c_rx_ok, rf_rx_ok, _ = generate_chaotic_carrier(key_benar, t_base, n_blocks=n_blocks)
    _, c_rx_bad, rf_rx_bad, _ = generate_chaotic_carrier(key_salah, t_base, n_blocks=n_blocks)

    rng = np.random.default_rng(42)
    snr_kanal_list = [40.0, 25.0, 15.0]
    rekaman_plot = []

    print("\n=== HASIL DEKRIPSI TERHADAP DERAU KANAL AWGN ===")
    for snr_ch in snr_kanal_list:
        vout_noisy = add_awgn(vout_clean, snr_kanal_db=snr_ch, rng=rng)
        s_hat_ok = -(vout_noisy + (rf_rx_ok / r1_ohm) * c_rx_ok) * (r2_ohm / rf_rx_ok)
        s_hat_bad = -(vout_noisy + (rf_rx_bad / r1_ohm) * c_rx_bad) * (r2_ohm / rf_rx_bad)

        mse_ok, snr_ok, corr_ok = compute_metrics(s_use, s_hat_ok)
        mse_bad, snr_bad, corr_bad = compute_metrics(s_use, s_hat_bad)
        rekaman_plot.append((snr_ch, s_hat_ok, mse_ok, snr_ok, corr_ok))

        print(
            f"Kanal AWGN {snr_ch:4.1f} dB | "
            f"Kunci Benar: MSE={mse_ok:.4e}, SNR={snr_ok:6.2f} dB, Corr={corr_ok:+.4f} | "
            f"Kunci Salah: MSE={mse_bad:.4e}, SNR={snr_bad:6.2f} dB, Corr={corr_bad:+.4f}"
        )

    fig, axs = plt.subplots(4, 1, figsize=(10, 8.5), sharex=True)
    axs[0].plot(t_use, s_use, color="tab:blue")
    axs[0].set_title("1. Sinyal Sensor Asli s(t)")

    for i, (snr_ch, s_hat_ok, mse_ok, snr_ok, corr_ok) in enumerate(rekaman_plot, start=1):
        axs[i].plot(t_use, s_hat_ok, color="tab:green")
        axs[i].set_title(
            f"{i+1}. Dekripsi Kunci Benar pada Kanal AWGN {snr_ch:.0f} dB | "
            f"SNR: {snr_ok:.2f} dB | Corr: {corr_ok:+.4f}"
        )

    axs[3].set_xlabel("Waktu (s)")
    plt.tight_layout()
    plt.show()