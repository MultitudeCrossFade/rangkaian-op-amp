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
    """Menurunkan tap digipot (0..255), nilai Rf (Ohm), dan parameter rho Lorenz dari kunci SHA-256."""
    msg = master_seed + f":block:{block_idx}".encode("utf-8")
    digest = hashlib.sha256(msg).digest()
    tap = digest[0]
    norm = tap / 255.0
    r_ohm = r_min + norm * (r_max - r_min)
    rho = 24.0 + norm * 8.0  # rentang chaotic aman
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
    """Membangkitkan sinyal carrier chaotic Lorenz per blok beserta log nilai Rf."""
    total = len(t_arr)
    block_size = total // n_blocks
    t_use = t_arr[: block_size * n_blocks]

    state = np.array([0.1, 0.0, 0.0], dtype=float)
    carrier_list = []
    rf_list = []
    log = []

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
        c_seg = x_seg / (np.max(np.abs(x_seg)) + 1e-9)  # normalisasi ~[-1, 1] V
        carrier_list.append(c_seg)
        rf_list.append(np.full_like(t_seg, r_ohm))
        state = sol.y[:, -1]

    return t_use, np.concatenate(carrier_list), np.concatenate(rf_list), log


def format_pwl_pairs(t_arr: np.ndarray, v_arr: np.ndarray, max_points: int = 250) -> str:
    """Mengubah array waktu dan tegangan menjadi string pasangan PWL 't1 v1 t2 v2 ...'."""
    if len(t_arr) > max_points:
        idx = np.linspace(0, len(t_arr) - 1, max_points, dtype=int)
        t_sub = t_arr[idx]
        v_sub = v_arr[idx]
    else:
        t_sub = t_arr
        v_sub = v_arr

    # Pastikan titik pertama tepat t=0.0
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
    """Menjalankan 1 segmen summing amplifier di ngspice dengan input PWL inline."""
    t_local = t_seg - t_seg[0]
    dur = float(t_local[-1])
    step = float(t_local[1] - t_local[0])

    pwl_c_str = format_pwl_pairs(t_local, vc_seg)
    pwl_s_str = format_pwl_pairs(t_local, vs_seg)

    work_dir = Path(__file__).resolve().parent
    netlist_name = f"chaotic_seg_{seg_idx}.cir"
    out_name = f"chaotic_seg_{seg_idx}.txt"
    netlist_path = work_dir / netlist_name

    netlist = (
        f"* Chaotic Masking Summing Amplifier (PWL Inline)\n"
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
    t_sim = raw[:, 0]
    vout_sim = raw[:, 1]
    return np.interp(t_local, t_sim, vout_sim)


def compute_metrics(s_true: np.ndarray, s_hat: np.ndarray) -> tuple[float, float]:
    err = s_true - s_hat
    mse = float(np.mean(err ** 2))
    sig_pow = float(np.mean(s_true ** 2)) + 1e-12
    snr_db = 10.0 * np.log10(sig_pow / (mse + 1e-12))
    return mse, snr_db


if __name__ == "__main__":
    ngspice_exe = r"C:\Users\TUF\Downloads\op-amp\Spice64\bin\ngspice_con.exe"
    r1_ohm = 20000.0
    r2_ohm = 250000.0

    # 1. Buat sumbu waktu & sinyal sensor sintetis
    t_base = np.linspace(0.0, 2.0, 1000)
    s_base = 0.7 * np.sin(2 * np.pi * 2.0 * t_base) + 0.3 * np.cos(2 * np.pi * 5.0 * t_base)

    key_benar = b"kunci-rahasia-riset-2026"
    key_salah = b"kunci-penyadak-salah-000"

    n_blocks = 4
    t_use, c_tx, rf_tx, log_tx = generate_chaotic_carrier(key_benar, t_base, n_blocks=n_blocks)
    s_use = s_base[: len(t_use)]
    block_size = len(t_use) // n_blocks

    # 2. Jalankan enkripsi di ngspice per segmen
    print("Menjalankan simulasi enkripsi chaotic masking di ngspice...")
    vout_tx_list = []
    for b in range(n_blocks):
        idx0, idx1 = b * block_size, (b + 1) * block_size
        rf_b = log_tx[b][2]
        print(f"  Blok {b}: Tap={log_tx[b][1]:3d} | Rf={rf_b:8.2f} Ohm | rho={log_tx[b][3]:.3f}")
        vout_seg = run_ngspice_pwl_segment(
            seg_idx=b,
            t_seg=t_use[idx0:idx1],
            vc_seg=c_tx[idx0:idx1],
            vs_seg=s_use[idx0:idx1],
            rf_ohm=rf_b,
            ngspice_exe=ngspice_exe,
            r1_ohm=r1_ohm,
            r2_ohm=r2_ohm,
        )
        vout_tx_list.append(vout_seg)

    vout_tx = np.concatenate(vout_tx_list)

    # 3. Dekripsi di sisi penerima (kunci benar vs kunci salah)
    _, c_rx_ok, rf_rx_ok, _ = generate_chaotic_carrier(key_benar, t_base, n_blocks=n_blocks)
    _, c_rx_bad, rf_rx_bad, _ = generate_chaotic_carrier(key_salah, t_base, n_blocks=n_blocks)

    # Karena inverting summing amplifier: Vout = -(Rf/R1)*Vc - (Rf/R2)*Vs
    s_hat_ok = -(vout_tx + (rf_rx_ok / r1_ohm) * c_rx_ok) * (r2_ohm / rf_rx_ok)
    s_hat_bad = -(vout_tx + (rf_rx_bad / r1_ohm) * c_rx_bad) * (r2_ohm / rf_rx_bad)

    mse_ok, snr_ok = compute_metrics(s_use, s_hat_ok)
    mse_bad, snr_bad = compute_metrics(s_use, s_hat_bad)

    print("\nHasil Dekripsi dari Keluaran ngspice:")
    print(f"  KUNCI BENAR -> MSE: {mse_ok:.6e} | SNR: {snr_ok:.2f} dB")
    print(f"  KUNCI SALAH -> MSE: {mse_bad:.6e} | SNR: {snr_bad:.2f} dB")

    # 4. Plot 4 panel
    fig, axs = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    axs[0].plot(t_use, s_use, color="tab:blue")
    axs[0].set_title("1. Sinyal Sensor Asli s(t)")

    axs[1].plot(t_use, vout_tx, color="tab:gray")
    axs[1].set_title("2. Keluaran Terenkripsi ngspice V_out(t) (PWL Lorenz + Rf Dinamis)")

    axs[2].plot(t_use, s_hat_ok, color="tab:green")
    axs[2].set_title(f"3. Dekripsi Kunci Benar (SNR: {snr_ok:.2f} dB)")

    axs[3].plot(t_use, s_hat_bad, color="tab:red")
    axs[3].set_title(f"4. Dekripsi Kunci Salah (SNR: {snr_bad:.2f} dB)")
    axs[3].set_xlabel("Waktu (s)")

    plt.tight_layout()
    plt.show()
