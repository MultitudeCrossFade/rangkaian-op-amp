import csv
import hashlib
import subprocess
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


class SoCKeyManager:
    """Behavioral model manajemen kunci & re-keying untuk SoC/FPGA (mis. PYNQ-Z2)."""

    def __init__(self, master_seed: bytes, r_min: float = 18000.0, r_max: float = 22000.0):
        self.master_seed = master_seed
        self.r_min = r_min
        self.r_max = r_max

    def get_block_params(self, block_idx: int) -> tuple[int, float, float]:
        msg = self.master_seed + f":block:{block_idx}".encode("utf-8")
        digest = hashlib.sha256(msg).digest()
        tap = digest[0]  # 8-bit tap digipot (0..255)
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
    """Menjalankan 1 blok waktu osilator op-amp Lorenz di ngspice dengan kondisi awal tertentu."""
    u0, v0, w0 = init_state
    work_dir = Path(__file__).resolve().parent
    netlist_name = f"rekey_{tag}.cir"
    out_name = f"rekey_{tag}.txt"
    netlist_path = work_dir / netlist_name

    netlist = f"""* Rangkaian Op-Amp Integrator Miller Lorenz (Multi-Blok Re-keying)
.options reltol=1e-3 abstol=1e-6 vntol=1e-4 method=trap maxord=2
.ic v(u)={u0:.6f} v(v)={v0:.6f} v(w)={w0:.6f}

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


def simulate_rekeying_stream(
    ngspice_exe: str,
    key_mgr: SoCKeyManager,
    n_blocks: int = 4,
    block_dur: float = 5.0,
    pts_per_block: int = 500,
    block_offset: int = 0,
    label: str = "tx",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """Menjalankan simulasi multi-blok berurutan dengan state handoff antar-blok."""
    t_all, u_all, r_all, logs = [], [], [], []
    state = (0.1, 0.0, 0.0)
    t_local_grid = np.linspace(0.0, block_dur, pts_per_block, endpoint=False)

    for b in range(n_blocks):
        eff_idx = b + block_offset
        tap, r_ohm, rho = key_mgr.get_block_params(eff_idx)
        t_raw, u_raw, v_raw, w_raw = run_lorenz_opamp_block(
            ngspice_exe=ngspice_exe,
            rho_val=rho,
            init_state=state,
            t_dur=block_dur,
            t_step=0.01,
            tag=f"{label}_b{b}",
        )

        # Interpolasi ke grid waktu yang seragam
        u_seg = np.interp(t_local_grid, t_raw, u_raw)
        t_seg = t_local_grid + b * block_dur

        t_all.append(t_seg)
        u_all.append(u_seg)
        r_all.append(np.full_like(t_seg, r_ohm / 1000.0))  # dalam kOhm

        # Lanjutkan state akhir blok ini sebagai kondisi awal blok berikutnya
        state = (float(u_raw[-1]), float(v_raw[-1]), float(w_raw[-1]))
        logs.append({"blok": b, "eff_idx": eff_idx, "tap": tap, "r_ohm": round(r_ohm, 2), "rho": round(rho, 4)})

    return np.concatenate(t_all), np.concatenate(u_all), np.concatenate(r_all), logs


def compute_metrics(s_true: np.ndarray, s_hat: np.ndarray) -> tuple[float, float, float]:
    err = s_true - s_hat
    mse = float(np.mean(err ** 2))
    sig_pow = float(np.mean(s_true ** 2)) + 1e-12
    snr_db = 10.0 * np.log10(sig_pow / (mse + 1e-12))
    corr = float(np.corrcoef(s_true, s_hat)[0, 1])
    return mse, snr_db, corr


if __name__ == "__main__":
    ngspice_exe = r"C:\Users\TUF\Downloads\op-amp\Spice64\bin\ngspice_con.exe"
    alpha = 0.08
    n_blocks = 4
    block_dur = 5.0
    pts_per_block = 500

    key_tx = b"kunci-rahasia-riset-2026"
    key_beda1 = b"kunci-rahasia-riset-2027"

    mgr_tx = SoCKeyManager(key_tx)
    mgr_beda1 = SoCKeyManager(key_beda1)

    print("1. Menjalankan Pengirim (TX) Multi-Blok Re-keying di ngspice...")
    t_grid, u_tx, rf_tx_kohm, log_tx = simulate_rekeying_stream(
        ngspice_exe, mgr_tx, n_blocks=n_blocks, block_dur=block_dur, pts_per_block=pts_per_block, block_offset=0, label="tx"
    )
    for row in log_tx:
        print(f"   TX Blok {row['blok']}: Tap={row['tap']:3d} | Rf={row['r_ohm']:8.2f} Ohm | rho={row['rho']:.4f}")

    # Normalisasi carrier
    scale = np.max(np.abs(u_tx)) + 1e-9
    c_tx = u_tx / scale

    # Sinyal sensor & enkripsi masking
    s_true = 0.7 * np.sin(2 * np.pi * 0.25 * t_grid) + 0.3 * np.cos(2 * np.pi * 0.6 * t_grid)
    r_masked = c_tx + alpha * s_true

    # 2. Skenario Penerima (RX):
    # (a) Sinkron (kunci & counter cocok)
    c_rx_sync = u_tx / scale
    # (b) Beda 1 karakter kunci (2026 -> 2027)
    print("2. Menjalankan Penerima Beda 1 Karakter di ngspice...")
    _, u_rx_b1, _, _ = simulate_rekeying_stream(
        ngspice_exe, mgr_beda1, n_blocks=n_blocks, block_dur=block_dur, pts_per_block=pts_per_block, block_offset=0, label="b1"
    )
    c_rx_b1 = u_rx_b1 / scale
    # (c) Out-of-Sync: kunci benar tapi counter blok terlambat/meleset +1
    print("3. Menjalankan Penerima Desinkronisasi (Counter Blok +1) di ngspice...")
    _, u_rx_oos, _, _ = simulate_rekeying_stream(
        ngspice_exe, mgr_tx, n_blocks=n_blocks, block_dur=block_dur, pts_per_block=pts_per_block, block_offset=1, label="oos"
    )
    c_rx_oos = u_rx_oos / scale

    skenario = [
        ("Sinkron (Kunci & Counter Cocok)", c_rx_sync, "tab:green"),
        ("Kunci Beda 1 Karakter (2027)", c_rx_b1, "tab:orange"),
        ("Desinkronisasi (Counter +1 Blok)", c_rx_oos, "tab:red"),
    ]

    csv_path = Path(__file__).resolve().parent / "rekap_rekeying_ngspice.csv"
    hasil_plot = []
    print("\n=== HASIL EVALUASI RE-KEYING MULTI-BLOK (NGSPICE) ===")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Skenario", "MSE", "SNR_dB", "Korelasi"])
        for nama, c_rx, warna in skenario:
            s_hat = (r_masked - c_rx) / alpha
            mse, snr_db, corr = compute_metrics(s_true, s_hat)
            writer.writerow([nama, f"{mse:.6e}", f"{snr_db:.2f}", f"{corr:+.4f}"])
            hasil_plot.append((nama, s_hat, warna, mse, snr_db, corr))
            print(f"  {nama:34s} | MSE={mse:.4e} | SNR={snr_db:7.2f} dB | Corr={corr:+.4f}")

    print(f"\nRekap metrik disimpan ke: {csv_path}")

    # Visualisasi 4 panel
    fig, axs = plt.subplots(4, 1, figsize=(10.5, 9), sharex=True)
    axs[0].step(t_grid, rf_tx_kohm, where="post", color="tab:purple", linewidth=2)
    axs[0].set_ylabel("R_rho (kOhm)")
    axs[0].set_title("1. Jadwal Resistansi Re-keying Multi-Blok (Behavioral Model SoC)")

    for i, (nama, s_hat, warna, mse, snr_db, corr) in enumerate(hasil_plot, start=1):
        axs[i].plot(t_grid, s_hat, color=warna)
        axs[i].set_title(f"{i+1}. {nama} | SNR: {snr_db:.2f} dB | Corr: {corr:+.4f}")

    axs[3].set_xlabel("Waktu (s)")
    plt.tight_layout()
    plt.show()
