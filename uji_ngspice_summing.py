import subprocess
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def buat_netlist_summing(netlist_path: Path, rf_ohm: float = 10000.0, r1_ohm: float = 10000.0, r2_ohm: float = 125000.0):
    """Menulis file netlist SPICE untuk inverting summing amplifier dengan batas saturasi ±12V."""
    out_file = netlist_path.with_suffix(".txt").as_posix()

    netlist = f"""* Uji Summing Amplifier Chaotic Masking
V_c   in_c  0   SIN(0 1.0 20)
V_s   in_s  0   SIN(0 1.0 2)

R1    in_c  n_inv {r1_ohm}
R2    in_s  n_inv {r2_ohm}
Rf    n_inv vout  {rf_ohm}

* Model op-amp sederhana dengan penguatan besar dan saturasi +/- 12V
E_op  vout_raw 0 VALUE={{ -100000 * V(n_inv) }}
B_sat vout     0 V={{ max(-12, min(12, V(vout_raw))) }}

.tran 0.5m 1.0
.control
run
wrdata {out_file} v(in_c) v(in_s) v(vout)
.endc
.end
"""
    netlist_path.write_text(netlist, encoding="utf-8")
    return Path(out_file)


def jalankan_ngspice(netlist_path: Path, ngspice_cmd: str = "ngspice_con"):
    """Menjalankan ngspice dalam mode batch."""
    cmd = [ngspice_cmd, "-b", str(netlist_path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ngspice gagal:\n{result.stderr}\n{result.stdout}")


if __name__ == "__main__":
    netlist_file = Path("summing_amp.cir")

    # 1. Buat netlist (misal Rf = 10 kOhm, R1 = 10 kOhm -> gain carrier 1x, R2 = 125 kOhm -> gain sensor 0.08x)
    data_file = buat_netlist_summing(netlist_file, rf_ohm=10000.0, r1_ohm=10000.0, r2_ohm=125000.0)

    # 2. Jalankan ngspice
    jalankan_ngspice(
        netlist_file,
        ngspice_cmd=r"C:\Users\TUF\Downloads\op-amp\Spice64\bin\ngspice_con.exe",
    )

    # 3. Baca hasil simulasi dari file teks ngspice
    # Format wrdata: t v(in_c) t v(in_s) t v(vout)
    raw = np.loadtxt(data_file)
    t = raw[:, 0]
    v_c = raw[:, 1]
    v_s = raw[:, 3]
    v_out = raw[:, 5]

    # 4. Plot hasil
    fig, axs = plt.subplots(3, 1, figsize=(9, 6), sharex=True)
    axs[0].plot(t, v_s, color="tab:blue")
    axs[0].set_title("Sinyal Sensor V_s(t)")

    axs[1].plot(t, v_c, color="tab:orange")
    axs[1].set_title("Sinyal Carrier V_c(t)")

    axs[2].plot(t, v_out, color="tab:green")
    axs[2].set_title("Keluaran Summing Amplifier V_out(t)")
    axs[2].set_xlabel("Waktu (s)")

    plt.tight_layout()
    plt.show()
