import csv
import hashlib
import subprocess
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


class SoCKeyManager:
    """Behavioral model manajemen kunci & re-keying untuk SoC/FPGA (mis. Xilinx PYNQ-Z2)."""

    def __init__(self, master_seed: bytes, r_min: float = 18000.0, r_max: float = 22000.0):
        self.master_seed = master_seed
        self.r_min = r_min
        self.r_max = r_max

    def get_block_params(self, block_idx: int) -> tuple[int, float, float]:
        msg = self.master_seed + f":block:{block_idx}".encode("utf-8")
        digest = hashlib.sha256(msg).digest()
        tap = digest[0]
        norm = tap / 255.0
        r_ohm = self.r_min + norm * (self.r_max - self.r_min)
        rho = 24.0 + norm * 8.0
        return tap, r_ohm, rho


def run_lorenz_opamp_block(
    ngspice_exe: str,
    rho_val: float,
    init_state: tuple[float, float, float],
    t_dur: float = 5.0,
    t_step: float = 0.01,
    tag: str = "blk0",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Menjalankan 1 blok waktu osilator op-amp Lorenz di ngspice."""
    u0, v0, w0 = init_state
    work_dir = Path(__file__).resolve().parent
    netlist_name = f"rec_{tag}.cir"
    out_name = f"rec_{tag}.txt"
    netlist_path = work_dir / netlist_name

    netlist = f"""* Rangkaian Op-Amp Integrator Miller Lorenz (Uji Recovery & AWGN)
.options reltol=1e-3 abstol=1e-6 vntol=1e-4 method=trap maxord=2
.ic v(u)={u0:.6f} v(v)={v0:.6f} v(w)={w0:.6f}

B_iu   0 u_sum I={{ -1e-6 * 10 * (V(v) - V(u)) }}
C_u    u_sum u 1u
R_ufb  u_sum u 100Meg
E_u    u_pre 0 VALUE={{ -1e5 * V(u_sum) }}
R_uo   u_pre u 10

B_iv   0 v_sum I={{ -1e-6 * ({rho_val:.4f} * V(u) - V(v) - 10 * V(u) * V(w)) }}
C_v    v_sum v 1u
R_vfb  v_sum v 100Meg
E_v    v_pre 0 VALUE={{ -1e5 * V(v_sum) }}
R_vo   v_pre v 10

B_iw   0 w_sum I={{ -1e-6 * (10 * V(u) * V(v) - 2.6667 * V(w)) }}
C_w    w_sum w 1u
R_wfb  w_sum w 100Meg
E_w    w_pre 0 VALUE={{ -1e5 * V(w_sum) }}
R_wo   w_pre w 10

.tran {t_step} {t_dur} uic
.control
run
wrdata {out_name} v(u) v(v) v(w)
.endc
.end
"""
    netlist_path.write_text(netlist, encoding="utf-8")

    result = subprocess.run(
        [ngspice_exe, "-b", netlist_name],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ngspice gagal ({tag}):\n{result.stderr}\n{result.stdout}")

    raw = np.loadtxt(work_dir / out_name)
    return raw[:, 0], raw[:, 1], raw[:, 3], raw[:, 5]


def simulate_stream(
    ngspice_exe: str,
    key_mgr: SoCKeyManager,
    block_indices: list[int],
    block_dur: float = 5.0,
    pts_per_block: int = 500,
    label: str = "tx",
) -> tuple[np.ndarray, np.ndarray]:
    """Menjalankan urutan blok tertentu di ngspice dengan state handoff antar-blok."""
    t_all, u_all = [], []
    state = (0.1, 0.0, 0.0)
    t_local_grid = np.linspace(0.0, block_dur, pts_per_block, endpoint=False)

    for b_step, eff_idx in enumerate(block_indices):
        _, _, rho = key_mgr.get_block_params(eff_idx)
        t_raw, u_raw, v_raw, w_raw = run_lorenz_opamp_block(
            ngspice_exe=ngspice_exe,
            rho_val=rho,
            init_state=state,
            t_dur=block_dur,
            t_step=0.01,
            tag=f"{label}_{b_step}",
        )
        u_seg = np.interp(t_local_grid, t_raw, u_raw)
        t_seg = t_local_grid + b_step * block_dur
        t_all.append(t_seg)
        u_all.append(u_seg)
        state = (float(u_raw[-1]), float(v_raw[-1]), float(w_raw[-1]))

    return np.concatenate(t_all), np.concatenate(u_all)


def add_awgn(signal: np.ndarray, snr_kanal_db: float, rng: np.random.Generator) -> np.ndarray:
    sig_power = float(np.mean(signal ** 2)) + 1e-12
    snr_linear = 10.0 ** (snr_kanal_db / 10.0)
    noise_power = sig_power / snr_linear
    return signal + rng.normal(0.0, np.sqrt(noise_power), size=signal.shape)


def compute_metrics(s_true: np.ndarray, s_hat: np.ndarray) -> tuple[float, float, float]:
    err = s_true - s_hat
    mse = float(np.mean(err ** 2))
    sig_pow = float(np.mean(s_true ** 2)) + 1e-12
    snr_db = 10.0 * np.log10(sig_pow / (mse + 1e-12))
    corr = float(np.corrcoef(s_true, s_hat)[0, 1])
    return mse, snr_db, corr


def estimate_recovery_time(
    t_grid: np.ndarray,
    s_true: np.ndarray,
    s_hat: np.ndarray,
    t_resync: float,
    rel_tol: float = 0.05,
) -> float | None:
    """Mengukur waktu (detik) sejak t_resync hingga error relatif tetap di bawah ambang."""
    amp = float(np.max(np.abs(s_true))) + 1e-12
    mask_after = t_grid >= t_resync
    t_sub = t_grid[mask_after]
    err_rel = np.abs(s_true[mask_after] - s_hat[mask_after]) / amp

    for i in range(len(t_sub)):
        if np.all(err_rel[i:] <= rel_tol):
            return float(t_sub[i] - t_resync)
    return None


if __name__ == "__main__":
    ngspice_exe = r"C:\Users\TUF\Downloads\op-amp\Spice64\bin\ngspice_con.exe"
    alpha = 0.08
    block_dur = 5.0
    pts_per_block = 500
    t_resync = 10.0  # mulai blok ke-2 (0..5s blok 0, 5..10s blok 1, 10..15s blok 2)

    key_tx = b"kunci-rahasia-riset-2026"
    mgr_tx = SoCKeyManager(key_tx)

    # TX: blok [0, 1, 2, 3]
    # RX Recovery: sempat meleset ke blok 1 pada segmen ke-2 (blok [0, 1, 1, 2]),
    # lalu disinkronkan kembali ke blok 2 pada t = 10.0 s.
    print("1. Menjalankan TX [0, 1, 2, 3] di ngspice...")
    t_grid, u_tx = simulate_stream(ngspice_exe, mgr_tx, [0, 1, 2, 3], block_dur, pts_per_block, "tx_rec")

    print("2. Menjalankan RX Recovery [0, 1, 1, 2] (resync di t = 10.0 s) di ngspice...")
    _, u_rx_rec = simulate_stream(ngspice_exe, mgr_tx, [0, 1, 1, 2], block_dur, pts_per_block, "rx_rec")

    scale = np.max(np.abs(u_tx)) + 1e-9
    c_tx = u_tx / scale
    c_rx_rec = u_rx_rec / scale

    s_true = 0.7 * np.sin(2 * np.pi * 0.25 * t_grid) + 0.3 * np.cos(2 * np.pi * 0.6 * t_grid)
    r_clean = c_tx + alpha * s_true

    # (A) Uji Recovery Time tanpa derau kanal
    s_hat_rec_clean = (r_clean - c_rx_rec) / alpha
    rec_time = estimate_recovery_time(t_grid, s_true, s_hat_rec_clean, t_resync=t_resync, rel_tol=0.05)
    mse_rec, snr_rec, corr_rec = compute_metrics(s_true, s_hat_rec_clean)

    print("\n=== HASIL RECOVERY TIME (RESYNC DI t = 10.0 s) ===")
    print(f"  Recovery Time (<=5% amp): {rec_time if rec_time is not None else 'Belum pulih'} s")
    print(f"  Keseluruhan Stream        | MSE={mse_rec:.4e} | SNR={snr_rec:6.2f} dB | Corr={corr_rec:+.4f}")

    # (B) Uji Re-keying Sinkron pada Kanal AWGN (40 dB, 25 dB, 15 dB)
    rng = np.random.default_rng(42)
    csv_path = Path(__file__).resolve().parent / "rekap_recovery_awgn_ngspice.csv"
    print("\n=== HASIL RE-KEYING SINKRON PADA KANAL AWGN ===")

    rows_csv = [
        ["Skenario", "Kanal_AWGN_dB", "Recovery_Time_s", "MSE", "SNR_dB", "Korelasi"],
        [
            "Recovery Out-of-Sync (Resync t=10s)",
            "Bebas Derau",
            f"{rec_time:.3f}" if rec_time is not None else "N/A",
            f"{mse_rec:.6e}",
            f"{snr_rec:.2f}",
            f"{corr_rec:+.4f}",
        ],
    ]

    awgn_plots = []
    for snr_ch in [40.0, 25.0, 15.0]:
        r_noisy = add_awgn(r_clean, snr_kanal_db=snr_ch, rng=rng)
        s_hat_awgn = (r_noisy - c_tx) / alpha
        mse_n, snr_n, corr_n = compute_metrics(s_true, s_hat_awgn)
        rows_csv.append(["Re-keying Sinkron + AWGN", f"{snr_ch:.0f}", "N/A", f"{mse_n:.6e}", f"{snr_n:.2f}", f"{corr_n:+.4f}"])
        awgn_plots.append((snr_ch, s_hat_awgn, mse_n, snr_n, corr_n))
        print(f"  AWGN {snr_ch:4.1f} dB | MSE={mse_n:.4e} | SNR={snr_n:6.2f} dB | Corr={corr_n:+.4f}")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows_csv)
    print(f"\nRekap metrik disimpan ke: {csv_path}")

    # Plot 4 panel: Recovery + 3 tingkat AWGN
    fig, axs = plt.subplots(4, 1, figsize=(10.5, 9), sharex=True)
    axs[0].plot(t_grid, s_hat_rec_clean, color="tab:purple")
    axs[0].axvline(t_resync, color="black", linestyle="--", linewidth=1, label="Resync t=10s")
    axs[0].set_title(
        f"1. Recovery Setelah Desinkronisasi (Resync t=10s | Recovery Time: {rec_time:.2f} s | Corr: {corr_rec:+.4f})"
        if rec_time is not None
        else "1. Recovery Setelah Desinkronisasi"
    )
    axs[0].legend()

    for idx, (snr_ch, s_hat_n, mse_n, snr_n, corr_n) in enumerate(awgn_plots, start=1):
        axs[idx].plot(t_grid, s_hat_n, color="tab:green")
        axs[idx].set_title(f"{idx+1}. Re-keying Sinkron + AWGN {snr_ch:.0f} dB | SNR: {snr_n:.2f} dB | Corr: {corr_n:+.4f}")

    axs[3].set_xlabel("Waktu (s)")
    plt.tight_layout()
    plt.show()
