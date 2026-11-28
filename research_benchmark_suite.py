from typing import Dict, List
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class TheranosticsResearchBenchmark:
    """
    Suite Validasi Riset Komparatif (Siap-Publikasi):
      1. Evaluasi galat Single-Time-Point (Hänscheid vs Madsen vs Surrogate eGFR)
         terhadap Multi-Time-Point (MTP) Gold Standard + Analisis Bland-Altman.
      2. Simulasi kohort multi-siklus untuk membandingkan TCP/BED Tumor & NTCP Ginjal
         antara Protokol Tetap 7.4 GBq, SLSQP Statis, dan Kebijakan Adaptif MDP.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _compute_regression_and_bland_altman(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        diff = y_pred - y_true
        mape = float(np.mean(np.abs(diff) / np.maximum(y_true, 1e-6)) * 100.0)
        rmse = float(np.sqrt(np.mean(diff**2)))
        bias = float(np.mean(diff))
        sd_diff = float(np.std(diff, ddof=1))
        loa_95 = 1.96 * sd_diff
        pearson_r = float(np.corrcoef(y_true, y_pred)[0, 1])
        return {
            "MAPE (%)": round(mape, 2),
            "RMSE (Gy)": round(rmse, 3),
            "Bias (Gy)": round(bias, 3),
            "LoA ±1.96 SD (Gy)": round(loa_95, 3),
            "Pearson r": round(pearson_r, 4),
        }

    def run_stp_vs_mtp_benchmark(
        self,
        n_patients: int = 300,
        sampling_hour: float = 48.0,
        spect_noise_cv: float = 0.04,
    ) -> Dict:
        """
        Membandingkan 3 estimator Single-Time-Point (STP) terhadap Ground-Truth
        Multi-Time-Point (MTP 4h, 24h, 72h, 168h).
        """
        weight_kg = self.rng.normal(72.0, 12.0, n_patients).clip(45.0, 130.0)
        egfr = self.rng.normal(74.0, 18.0, n_patients).clip(28.0, 125.0)
        renal_suv = self.rng.lognormal(np.log(5.2), 0.25, n_patients)

        # T_eff ginjal pasien sebenarnya bergantung pada klirens eGFR + variabilitas biologis
        true_teff_kidney = (52.0 * ((75.0 / egfr) ** 0.38) * self.rng.normal(1.0, 0.13, n_patients)).clip(25.0, 115.0)
        lam_true = np.log(2.0) / true_teff_kidney

        # Ground Truth MTP Dosis Ginjal per 7.4 GBq (Gy)
        wt_factor = 70.0 / weight_kg
        true_dose_gy = 7.4 * 0.14 * renal_suv * wt_factor * (true_teff_kidney / 52.0)

        # Pengukuran kuantitatif SPECT/CT pada satu titik waktu `sampling_hour`
        s_times_act_t = true_dose_gy * lam_true * np.exp(-lam_true * sampling_hour) * self.rng.normal(
            1.0, spect_noise_cv, n_patients
        )

        # 1. Metode Analitik Hänscheid: TIAC = 2 * A(t) * t / ln(2)
        pred_hanscheid = (2.0 * s_times_act_t * sampling_hour) / np.log(2.0)

        # 2. Metode Mono-Eksponensial Populasi Madsen (T_eff_pop = 52 jam)
        lam_pop = np.log(2.0) / 52.0
        pred_madsen = s_times_act_t * np.exp(lam_pop * sampling_hour) / lam_pop

        # 3. Surrogate ML / Biokinetik Terkalibrasi eGFR (Tahap 1–2)
        teff_hat = 52.0 * ((75.0 / egfr) ** 0.38)
        lam_hat = np.log(2.0) / teff_hat
        pred_surrogate = s_times_act_t * np.exp(lam_hat * sampling_hour) / lam_hat

        methods = {
            f"Hänscheid STP ({int(sampling_hour)}h)": pred_hanscheid,
            f"Madsen Populasi ({int(sampling_hour)}h)": pred_madsen,
            f"Surrogate eGFR-Calibrated (Tahap 1–2, {int(sampling_hour)}h)": pred_surrogate,
        }

        summary_rows: List[Dict] = []
        for m_name, preds in methods.items():
            metrics = self._compute_regression_and_bland_altman(true_dose_gy, preds)
            summary_rows.append({"Metode Dosimetri STP": m_name, **metrics})

        return {
            "summary_df": pd.DataFrame(summary_rows),
            "true_dose_gy": true_dose_gy,
            "predictions": methods,
        }

    def run_cohort_regimen_trial(self, n_patients: int = 400, n_cycles: int = 4) -> pd.DataFrame:
        """
        Uji komparatif kohort heterogen untuk mengevaluasi trade-off Efikasi Tumor (BED10)
        vs Keamanan Ginjal (BED2.6) pada 3 kebijakan klinis.
        """
        egfr_base = self.rng.normal(72.0, 18.0, n_patients).clip(28.0, 125.0)
        d_tum = self.rng.lognormal(np.log(3.4), 0.28, n_patients)
        d_kid_base = self.rng.lognormal(np.log(0.84), 0.24, n_patients) * ((75.0 / egfr_base) ** 0.30)
        k_limit = np.where(egfr_base < 60.0, 28.0, 40.0)

        def _bed(d_gy: np.ndarray, teff: float, trep: float, ab: float) -> np.ndarray:
            lam = np.log(2.0) / teff
            mu = np.log(2.0) / trep
            return d_gy * (1.0 + (d_gy / ab) * (lam / (lam + mu)))

        results = []
        for policy_name in [
            "1. Protokol Standar Tetap (4 × 7.4 GBq)",
            "2. Optimasi Statis SLSQP (Tahap 4A)",
            "3. Kebijakan Adaptif Closed-Loop MDP (Tahap 4B)",
        ]:
            cum_t_bed = np.zeros(n_patients)
            cum_k_bed = np.zeros(n_patients)
            tot_act = np.zeros(n_patients)

            for c in range(n_cycles):
                v_ratio = np.exp(-0.012 * cum_t_bed)
                sink_mult = 1.0 + 0.25 * (1.0 - v_ratio)
                # Variabilitas intra-pasien antar siklus
                noise_k = self.rng.normal(1.0, 0.10, n_patients)
                d_kid_cyc = d_kid_base * sink_mult * noise_k

                if policy_name.startswith("1."):
                    act = np.full(n_patients, 7.4)
                elif policy_name.startswith("2."):
                    # Alokasi merata berbasis kuota ginjal awal tanpa koreksi umpan balik siklus berjalan
                    est_bed_per_gbq = _bed(d_kid_base, 52.0, 2.8, 2.6)
                    safe_gbq = np.clip((0.92 * k_limit / n_cycles) / np.maximum(est_bed_per_gbq, 0.2), 2.5, 9.25)
                    act = safe_gbq
                else:
                    # Kebijakan adaptif MDP: menghitung sisa kuota ginjal aktual setelah siklus sebelumnya
                    rem_quota = np.maximum(k_limit - cum_k_bed, 0.0)
                    rem_cycles = n_cycles - c
                    est_bed_per_gbq = _bed(d_kid_base * sink_mult, 52.0, 2.8, 2.6)
                    target_cyc_quota = (0.94 * rem_quota) / rem_cycles
                    act = np.where(
                        rem_quota < 2.2,
                        0.0,
                        np.clip(target_cyc_quota / np.maximum(est_bed_per_gbq, 0.2), 2.5, 9.25),
                    )

                cum_t_bed += _bed(act * d_tum, 68.0, 1.5, 10.0)
                cum_k_bed += _bed(act * d_kid_cyc, 52.0, 2.8, 2.6)
                tot_act += act

            tox_rate = float(np.mean(cum_k_bed > k_limit) * 100.0)
            target_hit = float(np.mean(cum_t_bed >= 80.0) * 100.0)
            results.append(
                {
                    "Kebijakan Terapi": policy_name,
                    "Rata-Rata Aktivitas Total (GBq)": round(float(np.mean(tot_act)), 2),
                    "Median BED Tumor (Gy₁₀)": round(float(np.median(cum_t_bed)), 1),
                    "IQR BED Tumor (Gy₁₀)": f"{np.percentile(cum_t_bed, 25):.1f} – {np.percentile(cum_t_bed, 75):.1f}",
                    "Pencapaian Target ≥80 Gy₁₀ (%)": round(target_hit, 1),
                    "Median BED Ginjal (Gy₂.₆)": round(float(np.median(cum_k_bed)), 1),
                    "Insidensi Toksisitas Ginjal (%)": round(tox_rate, 1),
                }
            )

        return pd.DataFrame(results)


def render_tab_research_benchmark() -> None:
    """Komponen antarmuka Streamlit untuk Modul Benchmark Validasi Riset."""
    st.header("Tahap 6 (Ekspansi 5): Modul Benchmark Validasi Riset & Analisis Kohort")
    st.write(
        "Simulasi evaluasi komparatif siap-publikasi untuk memvalidasi akurasi estimasi "
        "**Single-Time-Point (STP)** terhadap **Multi-Time-Point (MTP)** serta membandingkan "
        "efikasi–keamanan protokol dosis pada kohort pasien heterogen."
    )

    c1, c2, c3 = st.columns(3)
    n_cohort = c1.slider("Ukuran Kohort Validasi (Pasien)", 100, 1000, 300, 50)
    stp_hour = c2.selectbox("Titik Waktu Pemindaian STP", [24.0, 48.0, 72.0], index=1)
    spect_cv = c3.slider("Derau Kuantifikasi SPECT (%)", 1, 10, 4, 1) / 100.0

    bench = TheranosticsResearchBenchmark(seed=42)
    stp_res = bench.run_stp_vs_mtp_benchmark(
        n_patients=n_cohort,
        sampling_hour=stp_hour,
        spect_noise_cv=spect_cv,
    )

    st.subheader(f"1. Benchmark Akurasi Dosimetri Single-Time-Point ({int(stp_hour)} Jam) vs MTP Gold Standard")
    st.dataframe(stp_res["summary_df"], use_container_width=True, hide_index=True)

    # Bland-Altman Plot untuk Surrogate eGFR-Calibrated vs Hänscheid
    true_d = stp_res["true_dose_gy"]
    pred_surr = stp_res["predictions"][f"Surrogate eGFR-Calibrated (Tahap 1–2, {int(stp_hour)}h)"]
    pred_hans = stp_res["predictions"][f"Hänscheid STP ({int(stp_hour)}h)"]

    fig_ba = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Korelasi Prediksi vs MTP Gold Standard",
            "Bland–Altman Plot (Surrogate eGFR-Calibrated)",
        ),
    )

    fig_ba.add_trace(
        go.Scatter(
            x=true_d,
            y=pred_hans,
            mode="markers",
            name="Hänscheid STP",
            marker=dict(color="#8D99AE", size=6, opacity=0.55),
        ),
        row=1,
        col=1,
    )
    fig_ba.add_trace(
        go.Scatter(
            x=true_d,
            y=pred_surr,
            mode="markers",
            name="Surrogate eGFR (Tahap 1–2)",
            marker=dict(color="#08D9D6", size=6, opacity=0.75),
        ),
        row=1,
        col=1,
    )
    max_axis = float(max(np.max(true_d), np.max(pred_surr))) * 1.05
    fig_ba.add_trace(
        go.Scatter(
            x=[0, max_axis],
            y=[0, max_axis],
            mode="lines",
            name="Garis Identitas (y = x)",
            line=dict(color="#FF2E63", dash="dash"),
        ),
        row=1,
        col=1,
    )

    mean_ba = 0.5 * (true_d + pred_surr)
    diff_ba = pred_surr - true_d
    bias_val = float(np.mean(diff_ba))
    sd_val = float(np.std(diff_ba, ddof=1))

    fig_ba.add_trace(
        go.Scatter(
            x=mean_ba,
            y=diff_ba,
            mode="markers",
            name="Selisih (Prediksi - MTP)",
            marker=dict(color="#00ADB5", size=6, opacity=0.75),
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    for y_line, lbl, col_hex in [
        (bias_val, f"Bias ({bias_val:+.2f} Gy)", "#F9ED69"),
        (bias_val + 1.96 * sd_val, f"+1.96 SD ({bias_val + 1.96 * sd_val:+.2f} Gy)", "#FF2E63"),
        (bias_val - 1.96 * sd_val, f"-1.96 SD ({bias_val - 1.96 * sd_val:+.2f} Gy)", "#FF2E63"),
    ]:
        fig_ba.add_hline(y=y_line, line_dash="dot", line_color=col_hex, annotation_text=lbl, row=1, col=2)

    fig_ba.update_xaxes(title_text="Dosis MTP Gold Standard (Gy)", row=1, col=1)
    fig_ba.update_yaxes(title_text="Dosis Estimasi STP (Gy)", row=1, col=1)
    fig_ba.update_xaxes(title_text="Rata-Rata Dosis (Gy)", row=1, col=2)
    fig_ba.update_yaxes(title_text="Selisih Prediksi − MTP (Gy)", row=1, col=2)
    fig_ba.update_layout(height=390, margin=dict(l=20, r=20, t=45, b=20))
    st.plotly_chart(fig_ba, use_container_width=True)

    st.subheader(f"2. Uji Komparatif Kohort Multi-Siklus (N = {n_cohort} Pasien)")
    cohort_df = bench.run_cohort_regimen_trial(n_patients=n_cohort, n_cycles=4)
    st.dataframe(cohort_df, use_container_width=True, hide_index=True)

    b1, b2 = st.columns(2)
    b1.download_button(
        label="⬇️ Unduh Tabel Benchmark STP vs MTP (.csv)",
        data=stp_res["summary_df"].to_csv(index=False),
        file_name=f"Benchmark_STP_vs_MTP_{int(stp_hour)}h.csv",
        mime="text/csv",
    )
    b2.download_button(
        label="⬇️ Unduh Tabel Uji Kohort Regimen (.csv)",
        data=cohort_df.to_csv(index=False),
        file_name=f"Cohort_Regimen_Trial_N{n_cohort}.csv",
        mime="text/csv",
    )
