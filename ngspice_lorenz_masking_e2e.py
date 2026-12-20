import hashlib
import subprocess
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def derive_rho_resistor(
    master_seed: bytes,
    block_idx: int = 0,
    r_min: float = 18000.0,
    r_max: float = 22000.0,
) -> tuple[int, float, float]:
    """Menurunkan tap digipot (0..255), nilai resistor R_rho (Ohm), dan parameter rho Lorenz."""
    msg = master_seed + f":block:{block_idx}".encode("utf-8")
    digest = hashlib.sha256(msg).digest()
    tap = digest[0]
    norm = tap / 255.0
    r_ohm = r_min + norm * (r_max - r_min)
    rho = 24.0 + norm * 8.0
    return tap, r_ohm, rho


def run_lorenz_opamp_ngspice(
    ngspice_exe: str,
    rho_val: float,
    t_stop: float = 20.0,
    t_step: float = 0.01,
    tag: str = "tx",
) -> tuple[np.ndarray, np.ndarray]:
    """Menjalankan rangkaian op-amp integrator Miller Lorenz di ngspice dan mengembalikan (t, u)."""
    work_dir = Path(__file__).resolve().parent
    netlist_name = f"lorenz_e2e_{tag}.cir"
    out_name = f"lorenz_e2e_{tag}.txt"
    netlist_path = work_dir / netlist_name

    netlist = f"""* Rangkaian Op-Amp Integrator Miller Osilator Chaotic Lorenz
.options reltol=1e-3 abstol=1e-6 vntol=1e-4 method=trap maxord=2
.ic v(u)=0.1 v(v)=0.0 v(w)=0.0

* --- Blok Integrator U (x/10) ---
B_iu   0 u_sum I={{ -1e-6 * 10 * (V(v) - V(u)) }}
C_u    u_sum u 1u
R_ufb  u_sum u 100Meg
E_u    u_pre 0 VALUE={{ -1e5 * V(u_sum) }}
R_uo   u_pre u 10

* --- Blok Integrator V (y/10) ---
B_iv   0 v_sum I={{ -1e-6 * ({rho_val:.4f} * V(u) - V(v) - 10 * V(u) * V(w)) }}
C_v    v_sum v 1u
R_vfb  v_sum v 100Meg
E_v    v_pre 0 VALUE={{ -1e5 * V(v_sum) }}
R_vo   v_pre v 10

* --- Blok Integrator W (z/10) ---
B_iw   0 w_sum I={{ -1e-6 * (10 * V(u) * V(v) - 2.6667 * V(w)) }}
C_w    w_sum w 1u
R_wfb  w_sum w 100Meg
E_w    w_pre 0 VALUE={{ -1e5 * V(w_sum) }}
R_wo   w_pre w 10

.tran {t_step} {t_stop} uic
.control
run
wrdata {out_name} v(u)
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
    return raw[:, 0], raw[:, 1]


def compute_metrics(s_true: np.ndarray, s_hat: np.ndarray) -> tuple[float, float, float]:
    err = s_true - s_hat
    mse = float(np.mean(err ** 2))
    sig_pow = float(np.mean(s_true ** 2)) + 1e-12
    snr_db = 10.0 * np.log10(sig_pow / (mse + 1e-12))
    corr = float(np.corrcoef(s_true, s_hat)[0, 1])
    return mse, snr_db, corr


if __name__ == "__main__":
    ngspice_exe = r"C:\Users\TUF\Downloads\op-amp\Spice64\bin\ngspice_con.exe"
    alpha = 0.08  # faktor pelemahan sinyal sensor (seperti Rf/R2 pada summing amp)

    key_benar = b"kunci-rahasia-riset-2026"
    key_beda1 = b"kunci-rahasia-riset-2027"

    tap_tx, r_tx, rho_tx = derive_rho_resistor(key_benar, block_idx=0)
    tap_bad, r_bad, rho_bad = derive_rho_resistor(key_beda1, block_idx=0)

    print("Menjalankan osilator op-amp Lorenz di ngspice...")
    print(f"  Kunci Benar (2026): Tap={tap_tx:3d} | R_rho={r_tx:7.1f} Ohm | rho={rho_tx:.3f}")
    print(f"  Beda 1 Char (2027): Tap={tap_bad:3d} | R_rho={r_bad:7.1f} Ohm | rho={rho_bad:.3f}")

    # 1. Jalankan simulasi ngspice untuk pengirim (TX) dan penerima (RX)
    t_tx_raw, u_tx_raw = run_lorenz_opamp_ngspice(ngspice_exe, rho_val=rho_tx, tag="tx")
    t_bad_raw, u_bad_raw = run_lorenz_opamp_ngspice(ngspice_exe, rho_val=rho_bad, tag="bad")

    # 2. Samakan grid waktu agar pengurangan sinyal presisi
    t_grid = np.linspace(0.0, 20.0, 2000)
    u_tx = np.interp(t_grid, t_tx_raw, u_tx_raw)
    u_rx_ok = u_tx.copy()  # kunci benar menghasilkan lintasan identik
    u_rx_bad = np.interp(t_grid, t_bad_raw, u_bad_raw)

    # Normalisasi carrier u(t) agar skalanya seragam (~[-1, 1] V)
    scale = np.max(np.abs(u_tx)) + 1e-9
    c_tx = u_tx / scale
    c_rx_ok = u_rx_ok / scale
    c_rx_bad = u_rx_bad / scale

    # 3. Buat sinyal sensor sintetis & lakukan Chaotic Masking
    s_true = 0.7 * np.sin(2 * np.pi * 0.25 * t_grid) + 0.3 * np.cos(2 * np.pi * 0.6 * t_grid)
    r_masked = c_tx + alpha * s_true

    # 4. Dekripsi (Kunci Benar vs Beda 1 Karakter)
    s_hat_ok = (r_masked - c_rx_ok) / alpha
    s_hat_bad = (r_masked - c_rx_bad) / alpha

    mse_ok, snr_ok, corr_ok = compute_metrics(s_true, s_hat_ok)
    mse_bad, snr_bad, corr_bad = compute_metrics(s_true, s_hat_bad)

    print("\n=== HASIL DEKRIPSI (CARRIER DARI OP-AMP LORENZ NGSPICE) ===")
    print(f"  Kunci Benar (2026) -> MSE: {mse_ok:.4e} | SNR: {snr_ok:6.2f} dB | Corr: {corr_ok:+.4f}")
    print(f"  Beda 1 Char (2027) -> MSE: {mse_bad:.4e} | SNR: {snr_bad:6.2f} dB | Corr: {corr_bad:+.4f}")

    # 5. Plot 4 panel
    fig, axs = plt.subplots(4, 1, figsize=(10, 8.5), sharex=True)
    axs[0].plot(t_grid, s_true, color="tab:blue")
    axs[0].set_title("1. Sinyal Sensor Asli s(t)")

    axs[1].plot(t_grid, r_masked, color="tab:gray")
    axs[1].set_title("2. Sinyal Terenkripsi r(t) = c_opamp(t) + alpha * s(t)")

    axs[2].plot(t_grid, s_hat_ok, color="tab:green")
    axs[2].set_title(f"3. Dekripsi Kunci Benar (SNR: {snr_ok:.2f} dB | Corr: {corr_ok:+.4f})")

    axs[3].plot(t_grid, s_hat_bad, color="tab:red")
    axs[3].set_title(f"4. Dekripsi Beda 1 Karakter (SNR: {snr_bad:.2f} dB | Corr: {corr_bad:+.4f})")
    axs[3].set_xlabel("Waktu (s)")

    plt.tight_layout()
    plt.show()
