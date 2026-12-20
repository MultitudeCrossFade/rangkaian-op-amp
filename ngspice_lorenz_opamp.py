import hashlib
import subprocess
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def derive_rho_resistor(
    master_seed: bytes,
    block_idx: int,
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


def build_and_run_lorenz_opamp(
    ngspice_exe: str,
    rho_val: float,
    t_stop: float = 20.0,
    t_step: float = 0.01,
    tag: str = "kunci0",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Menjalankan simulasi rangkaian op-amp integrator sistem Lorenz langsung di ngspice."""
    work_dir = Path(__file__).resolve().parent
    netlist_name = f"lorenz_opamp_{tag}.cir"
    out_name = f"lorenz_opamp_{tag}.txt"
    netlist_path = work_dir / netlist_name

    # Sistem Lorenz terskala u = x/10, v = y/10, w = z/10:
    # du/dt = 10*(v - u)
    # dv/dt = rho*u - v - 10*u*w
    # dw/dt = 10*u*v - (8/3)*w
    #
    # Dengan integrator Miller: dV_out/dt = -I_in / C_fb
    # Maka untuk menghasilkan dV_out/dt = +F(u,v,w), kita alirkan arus masuk:
    # I_in = -C_fb * F(u,v,w) ke node summing (di dekat 0V / virtual ground).
    # Dengan C_fb = 1uF: I_in = -1e-6 * F(u,v,w).
    netlist = f"""* Rangkaian Op-Amp Integrator Miller Osilator Chaotic Lorenz
.options reltol=1e-3 abstol=1e-6 vntol=1e-4 method=trap maxord=2
.ic v(u)=0.1 v(v)=0.0 v(w)=0.0

* --- Blok Integrator U (x/10) ---
* dU/dt = 10*(V - U) -> I_in = -1e-6 * 10 * (V(v) - V(u))
B_iu   0 u_sum I={{ -1e-6 * 10 * (V(v) - V(u)) }}
C_u    u_sum u 1u
R_ufb  u_sum u 100Meg
E_u    u_pre 0 VALUE={{ -1e5 * V(u_sum) }}
R_uo   u_pre u 10

* --- Blok Integrator V (y/10) ---
* dV/dt = rho*U - V - 10*U*W
B_iv   0 v_sum I={{ -1e-6 * ({rho_val:.4f} * V(u) - V(v) - 10 * V(u) * V(w)) }}
C_v    v_sum v 1u
R_vfb  v_sum v 100Meg
E_v    v_pre 0 VALUE={{ -1e5 * V(v_sum) }}
R_vo   v_pre v 10

* --- Blok Integrator W (z/10) ---
* dW/dt = 10*U*V - (8/3)*W
B_iw   0 w_sum I={{ -1e-6 * (10 * V(u) * V(v) - 2.6667 * V(w)) }}
C_w    w_sum w 1u
R_wfb  w_sum w 100Meg
E_w    w_pre 0 VALUE={{ -1e5 * V(w_sum) }}
R_wo   w_pre w 10

.tran {t_step} {t_stop} uic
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
    t = raw[:, 0]
    u = raw[:, 1]
    v = raw[:, 3]
    w = raw[:, 5]
    return t, u, v, w


if __name__ == "__main__":
    ngspice_exe = r"C:\Users\TUF\Downloads\op-amp\Spice64\bin\ngspice_con.exe"

    key_a = b"kunci-rahasia-riset-2026"
    key_b = b"kunci-rahasia-riset-2027"  # beda 1 karakter

    tap_a, r_a, rho_a = derive_rho_resistor(key_a, block_idx=0)
    tap_b, r_b, rho_b = derive_rho_resistor(key_b, block_idx=0)

    print("Menjalankan simulasi rangkaian op-amp Lorenz langsung di ngspice...")
    print(f"  Kunci A (2026): Tap={tap_a:3d} | R_rho={r_a:7.1f} Ohm | rho={rho_a:.3f}")
    print(f"  Kunci B (2027): Tap={tap_b:3d} | R_rho={r_b:7.1f} Ohm | rho={rho_b:.3f}")

    t_a, u_a, v_a, w_a = build_and_run_lorenz_opamp(ngspice_exe, rho_val=rho_a, tag="A")
    t_b, u_b, v_b, w_b = build_and_run_lorenz_opamp(ngspice_exe, rho_val=rho_b, tag="B")

    fig = plt.figure(figsize=(11, 7))

    ax1 = fig.add_subplot(2, 2, 1)
    ax1.plot(t_a, u_a, color="tab:blue", label=f"Kunci A (rho={rho_a:.2f})")
    ax1.plot(t_b, u_b, color="tab:orange", alpha=0.8, label=f"Kunci B (rho={rho_b:.2f})")
    ax1.set_title("1. Tegangan Node u(t) = x/10 dari ngspice")
    ax1.set_xlabel("Waktu (s)")
    ax1.set_ylabel("Tegangan (V)")
    ax1.legend()

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(t_a, w_a, color="tab:green", label=f"Kunci A (rho={rho_a:.2f})")
    ax2.plot(t_b, w_b, color="tab:red", alpha=0.8, label=f"Kunci B (rho={rho_b:.2f})")
    ax2.set_title("2. Tegangan Node w(t) = z/10 dari ngspice")
    ax2.set_xlabel("Waktu (s)")
    ax2.set_ylabel("Tegangan (V)")
    ax2.legend()

    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(u_a, w_a, color="tab:blue", linewidth=0.8)
    ax3.set_title(f"3. Phase Portrait Atraktor Lorenz (Kunci A, rho={rho_a:.2f})")
    ax3.set_xlabel("u = x/10 (V)")
    ax3.set_ylabel("w = z/10 (V)")

    ax4 = fig.add_subplot(2, 2, 4)
    ax4.plot(u_b, w_b, color="tab:orange", linewidth=0.8)
    ax4.set_title(f"4. Phase Portrait Atraktor Lorenz (Kunci B, rho={rho_b:.2f})")
    ax4.set_xlabel("u = x/10 (V)")
    ax4.set_ylabel("w = z/10 (V)")

    plt.tight_layout()
    plt.show()
