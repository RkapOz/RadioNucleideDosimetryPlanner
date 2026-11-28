from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.ndimage import zoom
import streamlit as st
import plotly.graph_objects as go


@dataclass
class AlphaTandemProfile:
    """Profil dosimetri pasien-spesifik untuk terapi Alfa & Tandem Alpha-Beta."""
    # Koefisien dosis Lu-177 (Gy / GBq)
    d_lu_tumor_gy_gbq: float = 3.20
    d_lu_kidney_gy_gbq: float = 0.78
    d_lu_marrow_gy_gbq: float = 0.032
    d_lu_salivary_gy_gbq: float = 0.55

    # Koefisien dosis dasar Ac-225 atau Pb-212 pada RBE=5 (Gy_RBE5 / MBq)
    d_alpha_tumor_gyrbe_mbq: float = 7.40
    d_alpha_kidney_gyrbe_mbq: float = 1.10
    d_alpha_marrow_gyrbe_mbq: float = 0.052
    d_alpha_salivary_gyrbe_mbq: float = 2.05

    # Parameter mikro-dosimetri & rekoil anak luruh (MIRD Pamphlet No. 22)
    alpha_radionuclide: str = "Ac-225"   # "Ac-225" atau "Pb-212"
    rbe_alpha: float = 5.0
    bi213_tumor_escape_frac: float = 0.20  # Fraksi anak luruh lepas dari ikatan kelator tumor
    bi213_renal_trap_frac: float = 0.35    # Fraksi anak luruh lepas yang terperangkap di korteks ginjal

    # Parameter biokinetik & klinis
    t_eff_lu_tumor_h: float = 68.0
    t_eff_lu_kidney_h: float = 52.0
    baseline_egfr: float = 72.0
    has_renal_risk_factors: bool = False


class AlphaVSVKernelGenerator:
    """
    Generator Kernel Voxel S-Value (VSV) 3D untuk pemancar Alfa (Ac-225 & Pb-212)
    dengan opsi pembobotan RBE dan ekor foton gamma anak luruh.
    """

    ALPHA_SPECS: Dict[str, Dict] = {
        "Ac-225": {
            "half_life_hours": 238.08,   # 9.92 hari
            "e_alpha_mev": 27.56,        # 4 partikel alfa (Ac-225, Fr-221, At-217, Po-213)
            "e_beta_ic_mev": 0.68,       # Kontribusi beta/elektron konversi internal
            "photon_tail_coeff": 3.4e-5, # Gamma Fr-221 (218 keV) & Bi-213 (440 keV)
            "mu_soft_cm": 0.031,
            "bi213_energy_fraction": 8.32 / 27.56,  # 0.3019
        },
        "Pb-212": {
            "half_life_hours": 10.64,    # 10.64 jam (in vivo alpha generator via Bi-212/Po-212)
            "e_alpha_mev": 7.80,         # Cabang alfa Bi-212 (35.9%) + Po-212 (64.1%)
            "e_beta_ic_mev": 0.90,       # Beta Pb-212, Bi-212, Tl-208
            "photon_tail_coeff": 1.1e-4, # Gamma energi tinggi Tl-208 (2.61 MeV) & Pb-212 (239 keV)
            "mu_soft_cm": 0.024,
            "bi213_energy_fraction": 0.0,
        },
    }

    @classmethod
    def generate_3d_alpha_kernel(
        cls,
        radionuclide: str = "Ac-225",
        voxel_mm: float = 3.0,
        radius_voxels: int = 4,
        rbe_alpha: float = 5.0,
    ) -> np.ndarray:
        """
        Membangun kernel VSV 3D dalam satuan mGy_RBE / (MBq * s) pada jaringan lunak (rho = 1.04 g/cm^3).
        Karena jangkauan partikel alfa (< 0.09 mm) jauh lebih kecil dari ukuran voxel (3.0 mm),
        >99.8% energi alfa terdeposit di voxel sumber S(0,0,0), sedangkan voxel tetangga menerima dosis beta/gamma.
        """
        if radionuclide not in cls.ALPHA_SPECS:
            raise ValueError(f"Radionuklida alfa tidak didukung: {radionuclide}")

        spec = cls.ALPHA_SPECS[radionuclide]
        base_vox_mm = 3.0
        vol_cm3 = (base_vox_mm / 10.0) ** 3
        mass_kg = (vol_cm3 * 1.04) / 1000.0
        mev_to_mgy_per_mbqs = (1.602176634e-13 * 1e6 / mass_kg) * 1000.0

        # Self-dose voxel pusat (0,0,0) terbobot RBE
        beta_self_frac = 0.95 if radionuclide == "Ac-225" else 0.78
        s_self_rbe = (
            spec["e_alpha_mev"] * 0.999 * rbe_alpha
            + spec["e_beta_ic_mev"] * beta_self_frac * 1.0
        ) * mev_to_mgy_per_mbqs

        size = 2 * radius_voxels + 1
        kernel_3mm = np.zeros((size, size, size), dtype=np.float64)
        center = radius_voxels

        for z in range(size):
            for y in range(size):
                for x in range(size):
                    dz, dy, dx = abs(z - center), abs(y - center), abs(x - center)
                    if dz == 0 and dy == 0 and dx == 0:
                        kernel_3mm[z, y, x] = s_self_rbe
                    else:
                        r_cm = np.sqrt(dz**2 + dy**2 + dx**2) * (base_vox_mm / 10.0)
                        photon_dose = (spec["photon_tail_coeff"] * np.exp(-spec["mu_soft_cm"] * r_cm)) / (r_cm**2)
                        # Tambahkan bocoran elektron sekunder pada tetangga langsung (r = 1 voxel) untuk Pb-212
                        beta_spill = (0.018 * spec["e_beta_ic_mev"] * mev_to_mgy_per_mbqs) if (dz + dy + dx == 1) else 0.0
                        kernel_3mm[z, y, x] = photon_dose + beta_spill

        if np.isclose(voxel_mm, base_vox_mm, atol=1e-3):
            return kernel_3mm.astype(np.float32)

        total_energy_ref = np.sum(kernel_3mm) * (base_vox_mm**3)
        kernel_scaled = zoom(kernel_3mm, zoom=(base_vox_mm / voxel_mm), order=1)
        if kernel_scaled.shape[0] % 2 == 0:
            kernel_scaled = kernel_scaled[:-1, :-1, :-1]
        current_energy = np.sum(kernel_scaled) * (voxel_mm**3)
        if current_energy > 0:
            kernel_scaled *= total_energy_ref / current_energy

        return np.maximum(kernel_scaled, 0.0).astype(np.float32)


class TandemAlphaBetaOptimizer:
    """
    Optimizer Multi-Siklus untuk:
      1. Monoterapi Beta (Lu-177)
      2. Monoterapi Alfa (Ac-225 / Pb-212) dengan koreksi rekoil anak luruh
      3. Tandem Alpha-Beta Therapy (kombinasi simultan Lu-177 [GBq] + Ac-225 [MBq])
    """

    def __init__(
        self,
        profile: AlphaTandemProfile,
        n_cycles: int = 4,
        gamma_shrink: float = 0.012,
        kappa_sink: float = 0.25,
    ):
        self.profile = profile
        self.n_cycles = n_cycles
        self.gamma_shrink = gamma_shrink
        self.kappa_sink = kappa_sink

    def effective_alpha_unit_doses(self) -> Dict[str, float]:
        """Menghitung koefisien dosis efektif setelah penyesuaian skala RBE dan redistribusi Bi-213."""
        rbe_scale = self.profile.rbe_alpha / 5.0
        spec = AlphaVSVKernelGenerator.ALPHA_SPECS[self.profile.alpha_radionuclide]
        f_daughter = spec["bi213_energy_fraction"]

        d_tum_base = self.profile.d_alpha_tumor_gyrbe_mbq * rbe_scale
        d_kid_base = self.profile.d_alpha_kidney_gyrbe_mbq * rbe_scale
        d_mar_base = self.profile.d_alpha_marrow_gyrbe_mbq * rbe_scale
        d_sal_base = self.profile.d_alpha_salivary_gyrbe_mbq * rbe_scale

        # Translokasi anak luruh (Bi-213) dari tumor ke korteks ginjal
        escaped_tumor_dose = d_tum_base * f_daughter * self.profile.bi213_tumor_escape_frac
        d_tum_eff = d_tum_base - escaped_tumor_dose
        d_kid_eff = d_kid_base + (escaped_tumor_dose * self.profile.bi213_renal_trap_frac)

        return {
            "d_tumor_eff": round(d_tum_eff, 4),
            "d_kidney_eff": round(d_kid_eff, 4),
            "d_marrow_eff": round(d_mar_base, 4),
            "d_salivary_eff": round(d_sal_base, 4),
            "renal_bi213_penalty_pct": round(((d_kid_eff / max(d_kid_base, 1e-6)) - 1.0) * 100.0, 1),
        }

    @staticmethod
    def _beta_bed(dose_gy: float, t_eff_h: float, t_rep_h: float, alpha_beta: float) -> float:
        if dose_gy <= 0.0:
            return 0.0
        lam = np.log(2.0) / max(t_eff_h, 1e-3)
        mu = np.log(2.0) / max(t_rep_h, 1e-3)
        return float(dose_gy * (1.0 + (dose_gy / alpha_beta) * (lam / (lam + mu))))

    def simulate_tandem_regimen(self, lu_gbq_list: np.ndarray, alpha_mbq_list: np.ndarray) -> Dict:
        eff = self.effective_alpha_unit_doses()
        cum_tumor_bed_rbe = 0.0
        tot_kidney_bed_rbe = 0.0
        tot_marrow_gyrbe = 0.0
        tot_salivary_gyrbe = 0.0
        records: List[Dict] = []

        for k in range(self.n_cycles):
            v_ratio = float(np.exp(-self.gamma_shrink * cum_tumor_bed_rbe))
            sink_mult = 1.0 + self.kappa_sink * (1.0 - v_ratio)

            a_lu = float(lu_gbq_list[k])
            a_al = float(alpha_mbq_list[k])

            # Kontribusi Tumor (BED beta + dosis RBE alfa)
            bed_t_lu = self._beta_bed(a_lu * self.profile.d_lu_tumor_gy_gbq, self.profile.t_eff_lu_tumor_h, 1.5, 10.0)
            bed_t_al = a_al * eff["d_tumor_eff"]
            bed_t_cyc = bed_t_lu + bed_t_al

            # Kontribusi Ginjal (dengan efek sink)
            bed_k_lu = self._beta_bed(
                a_lu * self.profile.d_lu_kidney_gy_gbq * sink_mult, self.profile.t_eff_lu_kidney_h, 2.8, 2.6
            )
            bed_k_al = a_al * eff["d_kidney_eff"] * sink_mult
            bed_k_cyc = bed_k_lu + bed_k_al

            dm_cyc = (a_lu * self.profile.d_lu_marrow_gy_gbq + a_al * eff["d_marrow_eff"]) * sink_mult
            ds_cyc = (a_lu * self.profile.d_lu_salivary_gy_gbq + a_al * eff["d_salivary_eff"]) * sink_mult

            cum_tumor_bed_rbe += bed_t_cyc
            tot_kidney_bed_rbe += bed_k_cyc
            tot_marrow_gyrbe += dm_cyc
            tot_salivary_gyrbe += ds_cyc

            records.append(
                {
                    "Siklus": k + 1,
                    "Lu-177 (GBq)": round(a_lu, 2),
                    f"{self.profile.alpha_radionuclide} (MBq)": round(a_al, 2),
                    "Sink Mult": round(sink_mult, 3),
                    "BED Tumor (Gy_RBE)": round(bed_t_cyc, 2),
                    "BED Ginjal (Gy_RBE)": round(bed_k_cyc, 2),
                    "Dosis Saliva (Gy_RBE)": round(ds_cyc, 2),
                    "Dosis Sumsum (Gy_RBE)": round(dm_cyc, 3),
                }
            )

        return {
            "tot_lu_gbq": round(float(np.sum(lu_gbq_list)), 2),
            "tot_alpha_mbq": round(float(np.sum(alpha_mbq_list)), 2),
            "cum_tumor_bed_rbe": round(cum_tumor_bed_rbe, 2),
            "tot_kidney_bed_rbe": round(tot_kidney_bed_rbe, 2),
            "tot_marrow_gyrbe": round(tot_marrow_gyrbe, 3),
            "tot_salivary_gyrbe": round(tot_salivary_gyrbe, 2),
            "records": records,
        }

    def optimize_tandem_slsqp(
        self,
        max_lu_cycle_gbq: float = 9.25,
        max_alpha_cycle_mbq: float = 8.0,
        salivary_limit_gyrbe: float = 30.0,
        marrow_limit_gyrbe: float = 2.0,
    ) -> Dict:
        """
        Mengoptimalkan jadwal Tandem (Lu-177 GBq + Ac-225/Pb-212 MBq per siklus)
        serta membandingkannya dengan Monoterapi Lu-177 dan Monoterapi Alfa.
        """
        kidney_limit = (
            28.0 if (self.profile.baseline_egfr < 60.0 or self.profile.has_renal_risk_factors) else 36.0
        )
        n = self.n_cycles
        x0 = np.array([5.5] * n + [3.0] * n, dtype=np.float64)
        bounds = [(0.0, max_lu_cycle_gbq)] * n + [(0.0, max_alpha_cycle_mbq)] * n

        constraints = [
            {"type": "ineq", "fun": lambda x: kidney_limit - self.simulate_tandem_regimen(x[:n], x[n:])["tot_kidney_bed_rbe"]},
            {"type": "ineq", "fun": lambda x: marrow_limit_gyrbe - self.simulate_tandem_regimen(x[:n], x[n:])["tot_marrow_gyrbe"]},
            {"type": "ineq", "fun": lambda x: salivary_limit_gyrbe - self.simulate_tandem_regimen(x[:n], x[n:])["tot_salivary_gyrbe"]},
        ]

        res_tandem = minimize(
            fun=lambda x: -self.simulate_tandem_regimen(x[:n], x[n:])["cum_tumor_bed_rbe"],
            x0=x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-6, "maxiter": 300},
        )
        tandem_sim = self.simulate_tandem_regimen(res_tandem.x[:n], res_tandem.x[n:])

        # Pembanding 1: Monoterapi Lu-177 Optimal
        res_lu = minimize(
            fun=lambda a: -self.simulate_tandem_regimen(a, np.zeros(n))["cum_tumor_bed_rbe"],
            x0=np.full(n, 7.4),
            method="SLSQP",
            bounds=[(0.0, 11.1)] * n,
            constraints=[
                {"type": "ineq", "fun": lambda a: kidney_limit - self.simulate_tandem_regimen(a, np.zeros(n))["tot_kidney_bed_rbe"]},
                {"type": "ineq", "fun": lambda a: marrow_limit_gyrbe - self.simulate_tandem_regimen(a, np.zeros(n))["tot_marrow_gyrbe"]},
                {"type": "ineq", "fun": lambda a: salivary_limit_gyrbe - self.simulate_tandem_regimen(a, np.zeros(n))["tot_salivary_gyrbe"]},
            ],
        )
        lu_mono_sim = self.simulate_tandem_regimen(res_lu.x, np.zeros(n))

        # Pembanding 2: Monoterapi Alfa Optimal
        res_al = minimize(
            fun=lambda a: -self.simulate_tandem_regimen(np.zeros(n), a)["cum_tumor_bed_rbe"],
            x0=np.full(n, 4.0),
            method="SLSQP",
            bounds=[(0.0, max_alpha_cycle_mbq)] * n,
            constraints=[
                {"type": "ineq", "fun": lambda a: kidney_limit - self.simulate_tandem_regimen(np.zeros(n), a)["tot_kidney_bed_rbe"]},
                {"type": "ineq", "fun": lambda a: marrow_limit_gyrbe - self.simulate_tandem_regimen(np.zeros(n), a)["tot_marrow_gyrbe"]},
                {"type": "ineq", "fun": lambda a: salivary_limit_gyrbe - self.simulate_tandem_regimen(np.zeros(n), a)["tot_salivary_gyrbe"]},
            ],
        )
        al_mono_sim = self.simulate_tandem_regimen(np.zeros(n), res_al.x)

        return {
            "kidney_limit_gyrbe": kidney_limit,
            "salivary_limit_gyrbe": salivary_limit_gyrbe,
            "tandem": tandem_sim,
            "lu_monotherapy": lu_mono_sim,
            "alpha_monotherapy": al_mono_sim,
        }


def render_tab_alpha_tandem() -> None:
    """Komponen antarmuka Streamlit untuk Terapi Pemancar Alfa & Tandem RLT."""
    st.header("Tahap 6 (Ekspansi 1): Targeted Alpha Therapy (²²⁵Ac / ²¹²Pb) & Tandem RLT")

    c1, c2, c3, c4 = st.columns(4)
    alpha_iso = c1.selectbox("Radionuklida Pemancar Alfa", ["Ac-225", "Pb-212"])
    rbe_val = c2.slider("Pembobotan RBE Alfa", 3.0, 6.0, 5.0, 0.5)
    escape_frac = c3.slider("Fraksi Lepas Anak Luruh (²¹³Bi Escape)", 0.0, 0.45, 0.20, 0.05)
    renal_trap = c4.slider("Fraksi Penangkapan Ginjal (Renal Trap)", 0.0, 0.60, 0.35, 0.05)

    p1, p2, p3, p4 = st.columns(4)
    d_al_tum = p1.number_input(f"d_Tumor {alpha_iso} (Gy_RBE5/MBq)", 1.0, 25.0, 7.40, 0.20)
    d_al_kid = p2.number_input(f"d_Ginjal {alpha_iso} (Gy_RBE5/MBq)", 0.2, 5.0, 1.10, 0.05)
    d_al_sal = p3.number_input(f"d_Saliva {alpha_iso} (Gy_RBE5/MBq)", 0.2, 6.0, 2.05, 0.05)
    egfr_val = p4.slider("Baseline eGFR (mL/min)", 30, 120, 72)

    base_prof = st.session_state.get("patient_profile", None)
    profile = AlphaTandemProfile(
        d_lu_tumor_gy_gbq=getattr(base_prof, "d_tumor_gy_per_gbq", 3.20),
        d_lu_kidney_gy_gbq=getattr(base_prof, "d_kidney_gy_per_gbq", 0.78),
        d_lu_marrow_gy_gbq=getattr(base_prof, "d_marrow_gy_per_gbq", 0.032),
        d_lu_salivary_gy_gbq=getattr(base_prof, "d_salivary_gy_per_gbq", 0.55),
        d_alpha_tumor_gyrbe_mbq=d_al_tum,
        d_alpha_kidney_gyrbe_mbq=d_al_kid,
        d_alpha_salivary_gyrbe_mbq=d_al_sal,
        alpha_radionuclide=alpha_iso,
        rbe_alpha=rbe_val,
        bi213_tumor_escape_frac=escape_frac,
        bi213_renal_trap_frac=renal_trap,
        baseline_egfr=float(egfr_val),
        has_renal_risk_factors=(egfr_val < 60),
    )

    # Validasi Kernel VSV Mikro-dosimetri Alfa
    alpha_kernel = AlphaVSVKernelGenerator.generate_3d_alpha_kernel(
        radionuclide=alpha_iso, voxel_mm=3.0, radius_voxels=4, rbe_alpha=rbe_val
    )
    center = alpha_kernel.shape[0] // 2
    s_self = float(alpha_kernel[center, center, center])

    optimizer = TandemAlphaBetaOptimizer(profile=profile, n_cycles=4)
    eff_doses = optimizer.effective_alpha_unit_doses()
    opt_results = optimizer.optimize_tandem_slsqp()

    st.info(
        f"**Kernel VSV {alpha_iso} (RBE={rbe_val}):** $S(0,0,0) = {s_self:.2f}\\text{{ mGy}}_{{\\text{{RBE}}}}/(\\text{{MBq}}\\cdot\\text{{s}})$ | "
        f"**Efek Rekoil Anak Luruh:** $d_{{\\text{{tumor, eff}}}} = {eff_doses['d_tumor_eff']}\\text{{ Gy}}_{{\\text{{RBE}}}}/\\text{{MBq}}$, "
        f"$d_{{\\text{{ginjal, eff}}}} = {eff_doses['d_kidney_eff']}\\text{{ Gy}}_{{\\text{{RBE}}}}/\\text{{MBq}}$ "
        f"(+{eff_doses['renal_bi213_penalty_pct']}% beban ginjal akibat translokasi $^{{213}}\\text{{Bi}}$)."
    )

    # Tabel Perbandingan 3 Strategi: Monoterapi Lu-177 vs Monoterapi Alfa vs Tandem
    comp_df = pd.DataFrame(
        [
            {
                "Strategi Terapi": "Monoterapi Beta (Lu-177)",
                "Total Lu-177 (GBq)": opt_results["lu_monotherapy"]["tot_lu_gbq"],
                f"Total {alpha_iso} (MBq)": 0.0,
                "BED Tumor Total (Gy_RBE)": opt_results["lu_monotherapy"]["cum_tumor_bed_rbe"],
                "BED Ginjal (Gy_RBE)": opt_results["lu_monotherapy"]["tot_kidney_bed_rbe"],
                "Dosis Saliva (Gy_RBE)": opt_results["lu_monotherapy"]["tot_salivary_gyrbe"],
                "Dosis Sumsum (Gy_RBE)": opt_results["lu_monotherapy"]["tot_marrow_gyrbe"],
            },
            {
                "Strategi Terapi": f"Monoterapi Alfa ({alpha_iso})",
                "Total Lu-177 (GBq)": 0.0,
                f"Total {alpha_iso} (MBq)": opt_results["alpha_monotherapy"]["tot_alpha_mbq"],
                "BED Tumor Total (Gy_RBE)": opt_results["alpha_monotherapy"]["cum_tumor_bed_rbe"],
                "BED Ginjal (Gy_RBE)": opt_results["alpha_monotherapy"]["tot_kidney_bed_rbe"],
                "Dosis Saliva (Gy_RBE)": opt_results["alpha_monotherapy"]["tot_salivary_gyrbe"],
                "Dosis Sumsum (Gy_RBE)": opt_results["alpha_monotherapy"]["tot_marrow_gyrbe"],
            },
            {
                "Strategi Terapi": f"Tandem RLT ({alpha_iso} + Lu-177)",
                "Total Lu-177 (GBq)": opt_results["tandem"]["tot_lu_gbq"],
                f"Total {alpha_iso} (MBq)": opt_results["tandem"]["tot_alpha_mbq"],
                "BED Tumor Total (Gy_RBE)": opt_results["tandem"]["cum_tumor_bed_rbe"],
                "BED Ginjal (Gy_RBE)": opt_results["tandem"]["tot_kidney_bed_rbe"],
                "Dosis Saliva (Gy_RBE)": opt_results["tandem"]["tot_salivary_gyrbe"],
                "Dosis Sumsum (Gy_RBE)": opt_results["tandem"]["tot_marrow_gyrbe"],
            },
        ]
    )

    st.subheader("Perbandingan Efektivitas Radiobiologis: Monoterapi vs Tandem Alpha–Beta")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.subheader("Jadwal Dosis Terpersonalisasi per Siklus (Tandem Alpha–Beta)")
    df_tandem_cycles = pd.DataFrame(opt_results["tandem"]["records"])
    st.dataframe(df_tandem_cycles, use_container_width=True, hide_index=True)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[f"Siklus {r['Siklus']}" for r in opt_results["tandem"]["records"]],
            y=df_tandem_cycles["Lu-177 (GBq)"],
            name="Lu-177 (GBq)",
            marker_color="#08D9D6",
        )
    )
    fig.add_trace(
        go.Bar(
            x=[f"Siklus {r['Siklus']}" for r in opt_results["tandem"]["records"]],
            y=df_tandem_cycles[f"{alpha_iso} (MBq)"],
            name=f"{alpha_iso} (MBq)",
            marker_color="#FF2E63",
        )
    )
    fig.update_layout(
        barmode="group",
        title=f"Distribusi Aktivitas Tandem Optimal ({alpha_iso} Debulking + Lu-177 Maintenance)",
        yaxis_title="Aktivitas Injeksi (GBq untuk Lu-177 | MBq untuk Alfa)",
        height=360,
    )
    st.plotly_chart(fig, use_container_width=True)
