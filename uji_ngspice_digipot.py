import hashlib
import subprocess
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def derive_resistance(master_seed: bytes, block_idx: int, r_min: float = 8000.0, r_max: float = 15000.0) -> tuple[int, float]:
    """Menurunkan indeks tap digipot (8-bit) dan nilai resistansi Rf (Ohm) dari seed + counter."""
    msg = master_seed + f":block:{block_idx}".encode("utf-8")
    digest = hashlib.sha256(msg).digest()
    tap = digest[0]  # 0..255
    r_val = r_min + (tap / 255.0) * (r_max - r_min)
    return tap, r_val


def buat_netlist_segmen(
    netlist_path: Path,
    rf_ohm: float,
    t_start: float,
    t_end: float,
    r1_ohm: float = 10000.0,
    r2_ohm: float = 125000.0,
) -> Path:
    """Membuat netlist summing amplifier untuk satu segmen waktu dengan nilai Rf tertentu."""
    out_file = netlist_path.with_suffix(".txt").as_posix()
    step = 0.5e-3
    # Fasa digeser agar gelombang sinus tetap kontinu antar-segmen
    phase_c = 360.0 * 20.0 * t_start  # derajat untuk V_c (20 Hz)
    phase_s = 360.0 * 2.0 * t_start   # derajat untuk V_s (2 Hz)
    dur = t_end - t_start

    netlist = f"""* Segmen Summing Amplifier dengan Rf Dinamis
V_c   in_c  0   SIN(0 1.0 20 0 0 {phase_c})
V_s   in_s  0   SIN(0 1.0 2  0 0 {phase_s})

R1    in_c  n_inv {r1_ohm}
R2    in_s  n_inv {r2_ohm}
Rf    n_inv vout  {rf_ohm:.2f}

* Model op-amp sederhana dengan saturasi +/- 12V
E_op  vout_raw 0 VALUE={{ -100000 * V(n_inv) }}
B_sat vout     0 V={{ max(-12, min(12, V(vout_raw))) }}

.tran {step} {dur}
.control
run
wrdata {out_file} v(in_c) v(in_s) v(vout)
.endc
.end
"""
    netlist_path.write_text(netlist, encoding="utf-8")
    return Path(out_file)


def jalankan_ngspice(netlist_path: Path, ngspice_cmd: str):
    cmd = [ngspice_cmd, "-b", str(netlist_path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ngspice gagal:\n{result.stderr}\n{result.stdout}")


if __name__ == "__main__":
    ngspice_exe = r"C:\Users\TUF\Downloads\op-amp\Spice64\bin\ngspice_con.exe"
    master_seed = b"kunci-rahasia-riset-2026"

    n_blocks = 4
    block_dur = 0.25  # total 1.0 detik

    t_all, vc_all, vs_all, vout_all, rf_all = [], [], [], [], []

    print("Log Perubahan Resistansi Digipot (Rf) per Blok:")
    for b in range(n_blocks):
        tap, rf_val = derive_resistance(master_seed, b)
        t_start = b * block_dur
        t_end = (b + 1) * block_dur
        print(f"  Blok {b} ({t_start:.2f}-{t_end:.2f} s): Tap={tap:3d} | Rf={rf_val:8.2f} Ohm")

        netlist_file = Path(f"digipot_seg_{b}.cir")
        data_file = buat_netlist_segmen(netlist_file, rf_ohm=rf_val, t_start=t_start, t_end=t_end)
        jalankan_ngspice(netlist_file, ngspice_cmd=ngspice_exe)

        raw = np.loadtxt(data_file)
        t_seg = raw[:, 0] + t_start
        t_all.append(t_seg)
        vc_all.append(raw[:, 1])
        vs_all.append(raw[:, 3])
        vout_all.append(raw[:, 5])
        rf_all.append(np.full_like(t_seg, rf_val / 1000.0))  # dalam kOhm

    t_arr = np.concatenate(t_all)
    vs_arr = np.concatenate(vs_all)
    vout_arr = np.concatenate(vout_all)
    rf_arr = np.concatenate(rf_all)

    fig, axs = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axs[0].step(t_arr, rf_arr, where="post", color="tab:purple", linewidth=2)
    axs[0].set_ylabel("Rf (kOhm)")
    axs[0].set_title("1. Nilai Resistansi Digipot Rf(t) dari Kunci SHA-256")

    axs[1].plot(t_arr, vs_arr, color="tab:blue")
    axs[1].set_ylabel("V_s (V)")
    axs[1].set_title("2. Sinyal Sensor Asli V_s(t)")

    axs[2].plot(t_arr, vout_arr, color="tab:green")
    axs[2].set_ylabel("V_out (V)")
    axs[2].set_xlabel("Waktu (s)")
    axs[2].set_title("3. Keluaran Summing Amplifier V_out(t) dengan Rf Dinamis")

    plt.tight_layout()
    plt.show()
