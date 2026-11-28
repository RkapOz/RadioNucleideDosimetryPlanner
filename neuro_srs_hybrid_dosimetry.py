from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go


@dataclass
class IntracranialStructureSpec:
    """Spesifikasi radiobiologi & paparan dua modalitas untuk struktur intrakranial."""
    name: str
    category: str             # "Target" atau "OAR"
    alpha_beta_gy: float      # Rasio alpha/beta jaringan (Gy)
    t_rep_hours: float        # Waktu paruh perbaikan subletal (jam)
    prrt_dose_per_cycle_gy: float
    t_eff_prrt_hours: float
    srs_total_dose_gy: float
    eqd2_limit_gy: float      # Batas toleransi kumulatif QUANTEC / HyTEC / NRG
    clinical_endpoint: str


class NeuroSRSHybridPlanner:
    """
    Mesin Perhitungan Dosimetri Hibrida Neuro-Onkologi (PRRT + SRS/FSRT):
      - Mengonversi dosis PRRT (continuous exponentially decaying) & SRS/FSRT (hypofractionated)
        ke BED dan EQD2 spesifik jaringan.
      - Memperhitungkan faktor pemulihan jaringan saraf antar-modalitas (R_recover).
      - Menghitung sisa anggaran dosis (Dose Budget) yang aman untuk boost SRS atau siklus PRRT tambahan.
    """

    def __init__(
        self,
        structures: List[IntracranialStructureSpec],
        n_prrt_cycles: int = 4,
        srs_fractions: int = 1,
        inter_modality_recovery: float = 0.0,
    ):
        self.structures = structures
        self.n_prrt_cycles = max(int(n_prrt_cycles), 1)
        self.srs_fractions = max(int(srs_fractions), 1)
        self.recovery = float(np.clip(inter_modality_recovery, 0.0, 0.50))

    @staticmethod
    def prrt_bed_eqd2(
        dose_per_cycle_gy: float,
        n_cycles: int,
        t_eff_hours: float,
        t_rep_hours: float,
        alpha_beta_gy: float,
    ) -> Tuple[float, float]:
        if dose_per_cycle_gy <= 0.0 or n_cycles <= 0:
            return 0.0, 0.0
        lam = np.log(2.0) / max(t_eff_hours, 1e-3)
        mu = np.log(2.0) / max(t_rep_hours, 1e-3)
        g_inf = lam / (lam + mu)
        bed_single = dose_per_cycle_gy * (1.0 + (dose_per_cycle_gy / alpha_beta_gy) * g_inf)
        bed_total = bed_single * n_cycles
        eqd2_total = bed_total / (1.0 + (2.0 / alpha_beta_gy))
        return float(bed_total), float(eqd2_total)

    @staticmethod
    def srs_bed_eqd2(
        total_dose_gy: float,
        n_fractions: int,
        alpha_beta_gy: float,
    ) -> Tuple[float, float]:
        if total_dose_gy <= 0.0 or n_fractions <= 0:
            return 0.0, 0.0
        d_fx = total_dose_gy / n_fractions
        bed_total = total_dose_gy * (1.0 + (d_fx / alpha_beta_gy))
        eqd2_total = bed_total / (1.0 + (2.0 / alpha_beta_gy))
        return float(bed_total), float(eqd2_total)

    def evaluate_all_structures(self) -> pd.DataFrame:
        rows: List[Dict] = []
        for st_spec in self.structures:
            bed_p, eqd2_p = self.prrt_bed_eqd2(
                dose_per_cycle_gy=st_spec.prrt_dose_per_cycle_gy,
                n_cycles=self.n_prrt_cycles,
                t_eff_hours=st_spec.t_eff_prrt_hours,
                t_rep_hours=st_spec.t_rep_hours,
                alpha_beta_gy=st_spec.alpha_beta_gy,
            )
            bed_s, eqd2_s = self.srs_bed_eqd2(
                total_dose_gy=st_spec.srs_total_dose_gy,
                n_fractions=self.srs_fractions,
                alpha_beta_gy=st_spec.alpha_beta_gy,
            )

            eff_srs_eqd2 = eqd2_s * (1.0 - self.recovery)
            cum_bed = bed_p + bed_s * (1.0 - self.recovery)
            cum_eqd2 = eqd2_p + eff_srs_eqd2
            margin_eqd2 = st_spec.eqd2_limit_gy - cum_eqd2
            util_pct = (cum_eqd2 / max(st_spec.eqd2_limit_gy, 1e-3)) * 100.0

            if st_spec.category == "Target":
                status = "TERCAPAI (≥60 Gy EQD2)" if cum_eqd2 >= 60.0 else "SUB-TERAPEUTIK"
            else:
                if cum_eqd2 > st_spec.eqd2_limit_gy:
                    status = "MELAMPAUI BATAS"
                elif util_pct >= 85.0:
                    status = "WASPADA (>85%)"
                else:
                    status = "AMAN"

            rows.append(
                {
                    "Struktur Intrakranial": st_spec.name,
                    "Peran": st_spec.category,
                    "α/β (Gy)": st_spec.alpha_beta_gy,
                    "Fisik PRRT (Gy)": round(st_spec.prrt_dose_per_cycle_gy * self.n_prrt_cycles, 2),
                    "Fisik SRS (Gy)": round(st_spec.srs_total_dose_gy, 2),
                    "EQD2 PRRT (Gy)": round(eqd2_p, 2),
                    "EQD2 SRS (Gy)": round(eff_srs_eqd2, 2),
                    "EQD2 Kumulatif (Gy)": round(cum_eqd2, 2),
                    "BED Kumulatif (Gy)": round(cum_bed, 2),
                    "Batas Toleransi (Gy EQD2)": st_spec.eqd2_limit_gy,
                    "Sisa Margin (Gy EQD2)": round(margin_eqd2, 2),
                    "Status": status,
                    "Endpoint Klinis": st_spec.clinical_endpoint,
                }
            )
        return pd.DataFrame(rows)

    def compute_max_safe_srs_boost(self, oar_spec: IntracranialStructureSpec) -> float:
        """
        Menghitung dosis fisik maksimum SRS (Gy) dalam `self.srs_fractions` fraksi
        yang masih diizinkan untuk OAR tertentu setelah memperhitungkan beban PRRT.
        """
        _, eqd2_p = self.prrt_bed_eqd2(
            dose_per_cycle_gy=oar_spec.prrt_dose_per_cycle_gy,
            n_cycles=self.n_prrt_cycles,
            t_eff_hours=oar_spec.t_eff_prrt_hours,
            t_rep_hours=oar_spec.t_rep_hours,
            alpha_beta_gy=oar_spec.alpha_beta_gy,
        )
        rem_eqd2 = max(oar_spec.eqd2_limit_gy - eqd2_p, 0.0) / max(1.0 - self.recovery, 0.25)
        rem_bed = rem_eqd2 * (1.0 + (2.0 / oar_spec.alpha_beta_gy))

        # Selesaikan persamaan kuadrat: n * d * (1 + d / ab) = rem_bed
        n = float(self.srs_fractions)
        ab = oar_spec.alpha_beta_gy
        # (n / ab) * d^2 + n * d - rem_bed = 0
        disc = (n**2) + 4.0 * (n / ab) * rem_bed
        d_max_fx = (-n + np.sqrt(disc)) / (2.0 * (n / ab))
        return round(float(d_max_fx * n), 2)


def render_tab_neuro_srs_hybrid() -> None:
    """Komponen antarmuka Streamlit untuk Perencanaan Hibrida Neuro-Onkologi & SRS."""
    st.header("Tahap 6 (Ekspansi 3): Hybrid Neuro-Oncology & SRS Biophysical Planner")
    st.write(
        "Evaluasi akumulasi **EQD2 & BED intrakranial** untuk kombinasi terapi radionuklida (**PRRT** "
        "$^{177}\\text{Lu}$/$^{90}\\text{Y}$-DOTATATE) dan **Stereotactic Radiosurgery (SRS / FSRT)** "
        "pada tumor basis kranii, meningioma rekuren, atau glioma SSTR2+."
    )

    c1, c2, c3, c4 = st.columns(4)
    tumor_type = c1.selectbox(
        "Profil Tumor Intrakranial",
        [
            "Meningioma WHO Grade I–II (α/β = 3.76 Gy)",
            "Meningioma Atipikal/Anaplastik Grade III (α/β = 6.0 Gy)",
            "High-Grade Glioma / Glioblastoma SSTR2+ (α/β = 10.0 Gy)",
        ],
    )
    n_prrt_cycles = c2.slider("Jumlah Siklus PRRT", 1, 6, 4)
    srs_fx = c3.selectbox("Skema Fraksinasi SRS / FSRT", [1, 3, 5], index=0)
    recovery_pct = c4.slider("Pemulihan Saraf Antar-Modalitas (%)", 0, 50, 0, 5)

    ab_target = 3.76 if "Grade I–II" in tumor_type else (6.0 if "Grade III" in tumor_type else 10.0)

    with st.expander("Sesuaikan Parameter Dosis Fisik PRRT (Gy/siklus) & SRS (Gy total)", expanded=True):
        p1, p2, p3, p4 = st.columns(4)
        prrt_tum_cyc = p1.number_input("PRRT Tumor (Gy/siklus)", 0.5, 25.0, 6.20, 0.20)
        srs_tum_tot = p2.number_input("SRS Target GTV (Gy total)", 0.0, 40.0, 14.0, 0.5)
        srs_chiasm = p3.number_input("SRS Kiasma Optikum D0.03cc (Gy)", 0.0, 30.0, 8.5, 0.5)
        srs_brainstem = p4.number_input("SRS Batang Otak D0.03cc (Gy)", 0.0, 30.0, 11.0, 0.5)

        p5, p6, p7, p8 = st.columns(4)
        prrt_chiasm_cyc = p5.number_input("PRRT Kiasma (Gy/siklus)", 0.0, 5.0, 0.45, 0.05)
        prrt_stem_cyc = p6.number_input("PRRT Batang Otak (Gy/siklus)", 0.0, 5.0, 0.35, 0.05)
        srs_hippo = p7.number_input("SRS Hipokampus D40% (Gy)", 0.0, 20.0, 5.5, 0.5)
        srs_pituitary = p8.number_input("SRS Kelenjar Hipofisis (Gy)", 0.0, 30.0, 9.5, 0.5)

    structures = [
        IntracranialStructureSpec(
            name="Target Tumor Intrakranial (GTV)",
            category="Target",
            alpha_beta_gy=ab_target,
            t_rep_hours=1.5,
            prrt_dose_per_cycle_gy=prrt_tum_cyc,
            t_eff_prrt_hours=78.0,
            srs_total_dose_gy=srs_tum_tot,
            eqd2_limit_gy=85.0,
            clinical_endpoint="Kontrol Lokal Tumor (≥60–65 Gy EQD2)",
        ),
        IntracranialStructureSpec(
            name="Kiasma & Saraf Optikus (D0.03cc)",
            category="OAR",
            alpha_beta_gy=2.0,
            t_rep_hours=2.5,
            prrt_dose_per_cycle_gy=prrt_chiasm_cyc,
            t_eff_prrt_hours=54.0,
            srs_total_dose_gy=srs_chiasm,
            eqd2_limit_gy=54.0,
            clinical_endpoint="Neuropati Optik Induksi Radiasi (RION <5%)",
        ),
        IntracranialStructureSpec(
            name="Batang Otak / Brainstem (D0.03cc)",
            category="OAR",
            alpha_beta_gy=2.1,
            t_rep_hours=2.5,
            prrt_dose_per_cycle_gy=prrt_stem_cyc,
            t_eff_prrt_hours=54.0,
            srs_total_dose_gy=srs_brainstem,
            eqd2_limit_gy=54.0,
            clinical_endpoint="Nekrosis Batang Otak (<5% pada ≤54 Gy EQD2)",
        ),
        IntracranialStructureSpec(
            name="Hipokampus Bilateral (D40%)",
            category="OAR",
            alpha_beta_gy=2.0,
            t_rep_hours=2.0,
            prrt_dose_per_cycle_gy=0.25,
            t_eff_prrt_hours=48.0,
            srs_total_dose_gy=srs_hippo,
            eqd2_limit_gy=16.0,
            clinical_endpoint="Preservasi Memori & Neurokognitif (NRG CC001)",
        ),
        IntracranialStructureSpec(
            name="Kelenjar Hipofisis (SSTR2+ Fisiologis)",
            category="OAR",
            alpha_beta_gy=2.5,
            t_rep_hours=2.5,
            prrt_dose_per_cycle_gy=1.15,
            t_eff_prrt_hours=64.0,
            srs_total_dose_gy=srs_pituitary,
            eqd2_limit_gy=45.0,
            clinical_endpoint="Hipopituitarisme Sekunder (<15%)",
        ),
        IntracranialStructureSpec(
            name="Parenkim Otak Normal (Mean / V12)",
            category="OAR",
            alpha_beta_gy=2.0,
            t_rep_hours=2.0,
            prrt_dose_per_cycle_gy=0.20,
            t_eff_prrt_hours=48.0,
            srs_total_dose_gy=4.0,
            eqd2_limit_gy=50.0,
            clinical_endpoint="Radionekrosis Simptomatik Parenkim",
        ),
    ]

    planner = NeuroSRSHybridPlanner(
        structures=structures,
        n_prrt_cycles=n_prrt_cycles,
        srs_fractions=srs_fx,
        inter_modality_recovery=recovery_pct / 100.0,
    )
    df_eval = planner.evaluate_all_structures()

    # Tampilkan Plafon Aman SRS Maksimum yang Tersisa untuk OAR Kritis
    max_srs_chiasm = planner.compute_max_safe_srs_boost(structures[1])
    max_srs_stem = planner.compute_max_safe_srs_boost(structures[2])
    max_srs_hippo = planner.compute_max_safe_srs_boost(structures[3])

    m1, m2, m3 = st.columns(3)
    m1.metric(
        f"Plafon Aman SRS Kiasma ({srs_fx} fx)",
        f"{max_srs_chiasm} Gy",
        f"Sisa margin: {df_eval.loc[1, 'Sisa Margin (Gy EQD2)']} Gy EQD2",
    )
    m2.metric(
        f"Plafon Aman SRS Batang Otak ({srs_fx} fx)",
        f"{max_srs_stem} Gy",
        f"Sisa margin: {df_eval.loc[2, 'Sisa Margin (Gy EQD2)']} Gy EQD2",
    )
    m3.metric(
        f"Plafon Aman SRS Hipokampus ({srs_fx} fx)",
        f"{max_srs_hippo} Gy",
        f"Sisa margin: {df_eval.loc[3, 'Sisa Margin (Gy EQD2)']} Gy EQD2",
    )

    st.subheader("Tabel Audit Kumulatif EQD2 & BED Intrakranial (PRRT + SRS)")
    st.dataframe(df_eval, use_container_width=True, hide_index=True)

    # Visualisasi Stacked Bar Kontribusi EQD2 PRRT vs SRS terhadap Garis Batas QUANTEC/HyTEC
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df_eval["Struktur Intrakranial"],
            y=df_eval["EQD2 PRRT (Gy)"],
            name="Kontribusi PRRT (Gy EQD2)",
            marker_color="#08D9D6",
        )
    )
    fig.add_trace(
        go.Bar(
            x=df_eval["Struktur Intrakranial"],
            y=df_eval["EQD2 SRS (Gy)"],
            name="Kontribusi SRS/FSRT (Gy EQD2)",
            marker_color="#FF2E63",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df_eval["Struktur Intrakranial"],
            y=df_eval["Batas Toleransi (Gy EQD2)"],
            mode="markers+lines",
            name="Batas Toleransi / Target EQD2 (Gy)",
            line=dict(color="#F9ED69", width=2.5, dash="dash"),
            marker=dict(size=10, symbol="diamond"),
        )
    )
    fig.update_layout(
        barmode="stack",
        title="Akumulasi EQD2 Hibrida (PRRT + SRS) vs Batas Toleransi QUANTEC / HyTEC",
        yaxis_title="Equivalent Dose in 2 Gy Fractions — EQD2 (Gy)",
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)
