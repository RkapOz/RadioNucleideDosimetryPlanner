import io
import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional

import fpdf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
import streamlit as st

from slsqp_dose_optimizer import PatientDosimetryProfile, SLSQPDoseOptimizer
from adaptive_mdp_planner import AdaptiveMDPPlanner
from stage3_streamlit_ui import _create_calibrated_clinical_phantom
from dicom_vsv_dosimetry import ClinicalDicomDosimetry
from vsv_kernel_manager import VSVKernelManager


class DicomRTDoseExporter:
    """
    Mengekspor peta dosis voxel 3D (Gy) menjadi berkas DICOM RT-Dose (.dcm)
    sesuai standar NEMA PS3.3 (SOP Class 1.2.840.10008.5.1.4.1.1.481.2)
    dengan kalibrasi DoseGridScaling presisi untuk PACS, Weasis, dan 3D Slicer.
    """

    @staticmethod
    def export_3d_dose_to_dicom_bytes(
        dose_img: sitk.Image,
        patient_id: str = "THERANOSTICS-001",
        patient_name: str = "ANON^THERANOSTICS",
        radionuclide: str = "Lu-177",
        study_description: str = "3D VSV Radionuclide Dosimetry RT-Dose",
    ) -> bytes:
        dose_arr = sitk.GetArrayFromImage(dose_img).astype(np.float64)
        dose_arr = np.maximum(dose_arr, 0.0)
        max_gy = float(np.max(dose_arr))

        # Hitung DoseGridScaling agar seluruh rentang [0, max_gy] terpetakan presisi ke uint16
        grid_scaling = (max_gy / 65535.0) if max_gy > 0.0 else 1e-6
        scaled_uint16 = np.round(dose_arr / grid_scaling).astype(np.uint16)

        rtdose_sitk = sitk.GetImageFromArray(scaled_uint16)
        rtdose_sitk.CopyInformation(dose_img)

        now = datetime.now()
        study_uid = f"1.2.826.0.1.3680043.8.498.{uuid.uuid4().int % (10**18)}"
        series_uid = f"1.2.826.0.1.3680043.8.498.{uuid.uuid4().int % (10**18)}"
        sop_uid = f"1.2.826.0.1.3680043.8.498.{uuid.uuid4().int % (10**18)}"

        # Metadata DICOM RT-Dose standar
        rtdose_sitk.SetMetaData("0008|0016", "1.2.840.10008.5.1.4.1.1.481.2")  # RT Dose Storage SOP Class
        rtdose_sitk.SetMetaData("0008|0018", sop_uid)
        rtdose_sitk.SetMetaData("0008|0020", now.strftime("%Y%m%d"))
        rtdose_sitk.SetMetaData("0008|0030", now.strftime("%H%M%S"))
        rtdose_sitk.SetMetaData("0008|0060", "RTDOSE")
        rtdose_sitk.SetMetaData("0008|0070", "RadionuclideDosePlanner")
        rtdose_sitk.SetMetaData("0008|1030", study_description)
        rtdose_sitk.SetMetaData("0008|103e", f"VSV 3D Dose ({radionuclide})")
        rtdose_sitk.SetMetaData("0010|0010", patient_name)
        rtdose_sitk.SetMetaData("0010|0020", patient_id)
        rtdose_sitk.SetMetaData("0020|000d", study_uid)
        rtdose_sitk.SetMetaData("0020|000e", series_uid)
        rtdose_sitk.SetMetaData("0020|0011", "301")
        rtdose_sitk.SetMetaData("0020|0013", "1")
        rtdose_sitk.SetMetaData("3004|0002", "GY")          # DoseUnits
        rtdose_sitk.SetMetaData("3004|0004", "PHYSICAL")    # DoseType
        rtdose_sitk.SetMetaData("3004|000a", "PLAN")        # DoseSummationType
        rtdose_sitk.SetMetaData("3004|000e", f"{grid_scaling:.10e}")  # DoseGridScaling

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dcm = os.path.join(tmpdir, "rtdose_3d.dcm")
            writer = sitk.ImageFileWriter()
            writer.SetFileName(out_dcm)
            writer.Execute(rtdose_sitk)
            with open(out_dcm, "rb") as f:
                return f.read()


class ClinicalTumorBoardPDFGenerator:
    """
    Generator Laporan Klinis PDF A4 Terstruktur untuk Rekam Medis & Tumor Board:
      - Identitas & kalibrasi biokinetik pasien
      - Tabel jadwal aktivitas optimal SLSQP & proyeksi BED organ
      - Grafik cDVH 3D + Trajektori Kumulatif BED Ginjal
      - Lembar pengesahan Sp.KN-TM & Fisikawan Medik
    """

    @staticmethod
    def _render_summary_chart(
        dose_arr: np.ndarray,
        masks_np: Dict[str, np.ndarray],
        cycle_records: List[Dict],
        kidney_bed_limit: float,
    ) -> str:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=160)

        # Panel 1: Cumulative Dose-Volume Histogram (cDVH)
        max_d = max(float(np.max(dose_arr)) * 1.05, 5.0)
        bins = np.linspace(0.0, max_d, 180)
        palette = ["#D90429", "#0077B6", "#0096C7", "#2A9D8F", "#F77F00"]

        for idx, (voi_name, mask_bool) in enumerate(masks_np.items()):
            vox_doses = dose_arr[mask_bool]
            if vox_doses.size == 0:
                continue
            dvh_pct = [float(np.mean(vox_doses >= b) * 100.0) for b in bins]
            ax1.plot(bins, dvh_pct, color=palette[idx % len(palette)], lw=2.0, label=voi_name)

        ax1.set_title("Cumulative Dose-Volume Histogram (cDVH)", fontsize=9.5, fontweight="bold")
        ax1.set_xlabel("Dosis Serap (Gy)", fontsize=8.5)
        ax1.set_ylabel("Volume Struktur (%)", fontsize=8.5)
        ax1.set_ylim(0, 105)
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=7.2, loc="upper right")

        # Panel 2: Multi-Cycle Activity & Cumulative Kidney BED Trajectory
        cycles = [f"S{r['Siklus']}" for r in cycle_records]
        acts = [float(r["Aktivitas (GBq)"]) for r in cycle_records]
        cum_k_bed = np.cumsum([float(r["BED Ginjal (Gy_2.6)"]) for r in cycle_records]).tolist()

        ax2.bar(cycles, acts, color="#00B4D8", width=0.45, label="Aktivitas (GBq)")
        ax2.set_ylabel("Aktivitas Injeksi (GBq)", fontsize=8.5, color="#0077B6")
        ax2.set_ylim(0, max(max(acts) * 1.35, 10.0))
        ax2.set_title("Jadwal SLSQP & Akumulasi BED Ginjal", fontsize=9.5, fontweight="bold")
        ax2.grid(True, axis="y", alpha=0.3)

        ax2_t = ax2.twinx()
        ax2_t.plot(cycles, cum_k_bed, color="#E63946", marker="o", lw=2.0, label="Kumulatif BED Ginjal")
        ax2_t.axhline(kidney_bed_limit, color="#E63946", linestyle=":", lw=1.3, label=f"Batas ({kidney_bed_limit} Gy2.6)")
        ax2_t.set_ylabel("BED Ginjal (Gy2.6)", fontsize=8.5, color="#E63946")
        ax2_t.set_ylim(0, max(kidney_bed_limit * 1.25, max(cum_k_bed) * 1.15))

        plt.tight_layout()
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        fig.savefig(tmp.name, format="png")
        plt.close(fig)
        tmp.close()
        return tmp.name

    @classmethod
    def build_pdf_bytes(
        cls,
        patient_id: str,
        patient_name: str,
        radionuclide: str,
        profile: PatientDosimetryProfile,
        profile_source: str,
        opt_result: Dict,
        mdp_cycle1_rec: Dict,
        dose_arr: np.ndarray,
        masks_np: Dict[str, np.ndarray],
    ) -> bytes:
        nom = opt_result["nominal_metrics"]
        k_limit = opt_result["kidney_bed_limit_gy2_6"]
        chart_path = cls._render_summary_chart(dose_arr, masks_np, nom["cycle_records"], k_limit)

        try:
            pdf = fpdf.FPDF(orientation="P", unit="mm", format="A4")
            pdf.set_auto_page_break(auto=True, margin=14)
            pdf.add_page()

            # Header Banner
            pdf.set_fill_color(13, 33, 66)
            pdf.rect(0, 0, 210, 27, "F")
            pdf.set_text_color(255, 255, 255)
            pdf.set_font("Helvetica", "B", 13)
            pdf.set_xy(12, 7)
            pdf.cell(186, 6, "LAPORAN DOSIMETRI KLINIS & MULTIDISCIPLINARY TUMOR BOARD", ln=True)
            pdf.set_font("Helvetica", "", 8.5)
            pdf.set_x(12)
            pdf.cell(186, 5, "Radionuclide Dose Planner | Standar MIRD 20/21, ICRP 133, & EANM/RADAR", ln=True)

            # Blok Identitas Pasien & Kalibrasi
            pdf.set_text_color(20, 20, 20)
            pdf.set_xy(12, 32)
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(186, 6, "1. Identitas Pasien & Parameter Biokinetik Terkalibrasi", ln=True)

            pdf.set_fill_color(244, 247, 251)
            pdf.set_draw_color(200, 210, 225)
            pdf.rect(12, 39, 186, 24, "DF")

            pdf.set_font("Helvetica", "", 8.8)
            pdf.set_xy(15, 41)
            pdf.cell(90, 5, f"ID / Nama Pasien : {patient_id} / {patient_name}")
            pdf.cell(90, 5, f"Tanggal Evaluasi : {datetime.now().strftime('%d-%m-%Y %H:%M WIB')}", ln=True)
            pdf.set_x(15)
            pdf.cell(90, 5, f"Radiofarmaka     : {radionuclide}-Targeted Radioligand")
            pdf.cell(90, 5, f"Sumber Kalibrasi : {profile_source[:34]}", ln=True)
            pdf.set_x(15)
            pdf.cell(
                90,
                5,
                f"Koefisien Dosis  : Tumor {profile.d_tumor_gy_per_gbq:.2f} | Ginjal {profile.d_kidney_gy_per_gbq:.2f} Gy/GBq",
            )
            pdf.cell(
                90,
                5,
                f"Baseline eGFR    : {profile.baseline_egfr:.0f} mL/min (Batas Ginjal: {k_limit} Gy2.6)",
                ln=True,
            )

            # Tabel Jadwal Terapi Multi-Siklus (SLSQP & MDP)
            pdf.set_xy(12, 68)
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(186, 6, "2. Rencana Regimen Terpersonalisasi (SLSQP & Kebijakan Adaptif MDP)", ln=True)

            headers = ["Siklus", "Aktivitas (GBq)", "Sink Mult", "BED Tumor (Gy10)", "BED Ginjal (Gy2.6)", "Sumsum (Gy)"]
            widths = [22, 34, 26, 38, 38, 28]
            pdf.set_fill_color(24, 58, 106)
            pdf.set_text_color(255, 255, 255)
            pdf.set_font("Helvetica", "B", 8.5)
            pdf.set_x(12)
            for h, w in zip(headers, widths):
                pdf.cell(w, 6.5, h, border=1, align="C", fill=True)
            pdf.ln()

            pdf.set_text_color(20, 20, 20)
            pdf.set_font("Helvetica", "", 8.5)
            for idx, rec in enumerate(nom["cycle_records"]):
                pdf.set_fill_color(250, 252, 255) if idx % 2 == 0 else pdf.set_fill_color(255, 255, 255)
                pdf.set_x(12)
                vals = [
                    f"Siklus {rec['Siklus']}",
                    f"{rec['Aktivitas (GBq)']:.2f}",
                    f"{rec['Sink Multiplier']:.3f}x",
                    f"{rec['BED Tumor (Gy_10)']:.2f}",
                    f"{rec['BED Ginjal (Gy_2.6)']:.2f}",
                    f"{rec['Dosis Sumsum (Gy)']:.3f}",
                ]
                for v, w in zip(vals, widths):
                    pdf.cell(w, 6, v, border=1, align="C", fill=True)
                pdf.ln()

            # Baris Total Kumulatif
            pdf.set_font("Helvetica", "B", 8.5)
            pdf.set_fill_color(232, 240, 252)
            pdf.set_x(12)
            tot_vals = [
                "TOTAL",
                f"{nom['total_activity_gbq']:.2f} GBq",
                "-",
                f"{nom['tot_tumor_bed_gy10']:.2f} Gy10",
                f"{nom['tot_kidney_bed_gy2_6']:.2f} / {k_limit} Gy2.6",
                f"{nom['tot_marrow_dose_gy']:.3f} / 2.0 Gy",
            ]
            for v, w in zip(tot_vals, widths):
                pdf.cell(w, 6.5, v, border=1, align="C", fill=True)
            pdf.ln(9)

            # Rekomendasi Segera MDP Siklus 1
            pdf.set_font("Helvetica", "B", 9.2)
            pdf.set_x(12)
            pdf.cell(
                186,
                5.5,
                f"Rekomendasi Aksi MDP Siklus 1: Injeksi {mdp_cycle1_rec['rekomendasi_aktivitas_gbq']} GBq "
                f"(Sisa Kuota Ginjal: {mdp_cycle1_rec['sisa_kuota_bed_ginjal']} Gy2.6 | {mdp_cycle1_rec['kategori_egfr']})",
                ln=True,
            )

            # Grafik cDVH & Trajektori BED
            y_chart = pdf.get_y() + 3
            pdf.image(chart_path, x=12, y=y_chart, w=186)
            pdf.set_y(y_chart + 73)

            # Blok Pengesahan Klinis
            pdf.set_font("Helvetica", "B", 9.5)
            pdf.set_x(12)
            pdf.cell(186, 6, "3. Validasi & Pengesahan Tim Teranostik", ln=True)
            pdf.set_font("Helvetica", "", 8.3)
            pdf.set_x(12)
            pdf.cell(93, 5, "Dokter Spesialis Kedokteran Nuklir (Sp.KN-TM),")
            pdf.cell(93, 5, "Fisikawan Medik Bersertifikat,", ln=True)
            pdf.ln(11)
            pdf.set_x(12)
            pdf.cell(93, 5, "( ________________________________________ )")
            pdf.cell(93, 5, "( ________________________________________ )", ln=True)

            raw_out = pdf.output(dest="S") if hasattr(pdf, "output") else pdf.output()
            return raw_out.encode("latin-1") if isinstance(raw_out, str) else bytes(raw_out)
        finally:
            if os.path.exists(chart_path):
                os.remove(chart_path)


class FHIRTheranosticsExporter:
    """
    Membangun HL7 FHIR R4 Bundle (JSON) untuk integrasi SIMRS / Rekam Medis Elektronik:
      - Patient
      - DiagnosticReport (Dosimetry Summary)
      - Observation (Tumor BED10, Kidney BED2.6, Red Marrow Dose, Baseline eGFR)
      - MedicationRequest (Cycle-by-Cycle Radiopharmaceutical Prescription)
    """

    @staticmethod
    def build_fhir_r4_bundle(
        patient_id: str,
        patient_name: str,
        radionuclide: str,
        profile: PatientDosimetryProfile,
        opt_result: Dict,
    ) -> str:
        now_iso = datetime.now(timezone.utc).isoformat()
        nom = opt_result["nominal_metrics"]
        pat_uuid = f"urn:uuid:{uuid.uuid4()}"
        rep_uuid = f"urn:uuid:{uuid.uuid4()}"

        entries = [
            {
                "fullUrl": pat_uuid,
                "resource": {
                    "resourceType": "Patient",
                    "id": patient_id,
                    "identifier": [{"system": "urn:hospital:mrn", "value": patient_id}],
                    "name": [{"text": patient_name}],
                },
            }
        ]

        obs_specs = [
            ("Cumulative Tumor BED (alpha/beta=10 Gy)", nom["tot_tumor_bed_gy10"], "Gy"),
            ("Cumulative Kidney BED (alpha/beta=2.6 Gy)", nom["tot_kidney_bed_gy2_6"], "Gy"),
            ("Cumulative Red Marrow Absorbed Dose", nom["tot_marrow_dose_gy"], "Gy"),
            ("Baseline Estimated GFR", profile.baseline_egfr, "mL/min/1.73m2"),
        ]
        obs_refs = []
        for label_txt, val, unit in obs_specs:
            obs_uid = f"urn:uuid:{uuid.uuid4()}"
            obs_refs.append({"reference": obs_uid, "display": label_txt})
            entries.append(
                {
                    "fullUrl": obs_uid,
                    "resource": {
                        "resourceType": "Observation",
                        "status": "final",
                        "code": {"text": label_txt},
                        "subject": {"reference": pat_uuid},
                        "effectiveDateTime": now_iso,
                        "valueQuantity": {"value": float(val), "unit": unit},
                    },
                }
            )

        for rec in nom["cycle_records"]:
            med_uid = f"urn:uuid:{uuid.uuid4()}"
            entries.append(
                {
                    "fullUrl": med_uid,
                    "resource": {
                        "resourceType": "MedicationRequest",
                        "status": "draft",
                        "intent": "plan",
                        "medicationCodeableConcept": {
                            "text": f"{radionuclide}-Targeted Radiopharmaceutical (Cycle {rec['Siklus']})"
                        },
                        "subject": {"reference": pat_uuid},
                        "authoredOn": now_iso,
                        "dosageInstruction": [
                            {
                                "sequence": int(rec["Siklus"]),
                                "text": f"Administer {rec['Aktivitas (GBq)']} GBq IV infusion",
                                "doseAndRate": [
                                    {
                                        "doseQuantity": {
                                            "value": float(rec["Aktivitas (GBq)"]),
                                            "unit": "GBq",
                                        }
                                    }
                                ],
                            }
                        ],
                    },
                }
            )

        entries.append(
            {
                "fullUrl": rep_uuid,
                "resource": {
                    "resourceType": "DiagnosticReport",
                    "status": "final",
                    "category": [{"text": "Nuclear Medicine & Molecular Theranostics Dosimetry"}],
                    "code": {"text": f"{radionuclide} Personalized MIRD/VSV Dosimetry & SLSQP Plan"},
                    "subject": {"reference": pat_uuid},
                    "effectiveDateTime": now_iso,
                    "result": obs_refs,
                    "conclusion": (
                        f"Total optimized activity: {nom['total_activity_gbq']} GBq across {len(nom['cycle_records'])} cycles. "
                        f"Projected Tumor BED10: {nom['tot_tumor_bed_gy10']} Gy; "
                        f"Kidney BED2.6: {nom['tot_kidney_bed_gy2_6']} / {opt_result['kidney_bed_limit_gy2_6']} Gy."
                    ),
                },
            }
        )

        bundle = {
            "resourceType": "Bundle",
            "id": str(uuid.uuid4()),
            "type": "collection",
            "timestamp": now_iso,
            "entry": entries,
        }
        return json.dumps(bundle, indent=2)


def render_tab_clinical_export() -> None:
    """Komponen antarmuka Streamlit untuk Ekspor DICOM RT-Dose, PDF Resmi, & HL7 FHIR R4."""
    st.header("Tahap 6 (Ekspansi 4): Ekspor DICOM RT-Dose 3D, Laporan PDF, & HL7 FHIR R4")
    st.write(
        "Bangkitkan dokumen klinis siap-arsip untuk rekam medis elektronik, PACS/3D Slicer, "
        "dan integrasi SIMRS dari profil pasien aktif."
    )

    c1, c2, c3, c4 = st.columns(4)
    patient_id = c1.text_input("Nomor Rekam Medis (MRN)", value="RM-2026-0842")
    patient_name = c2.text_input("Nama / Inisial Pasien", value="TN. A.K. (58 TH)")
    radionuclide = c3.selectbox("Radiofarmaka", ["Lu-177", "Y-90", "I-131"], key="exp_rad")
    n_cycles = c4.number_input("Jumlah Siklus", 2, 6, 4, key="exp_cyc")

    prof: PatientDosimetryProfile = st.session_state["patient_profile"]
    source: str = st.session_state.get("profile_source", "Default Klinis")

    if st.button("Siapkan Paket Ekspor Klinis (DICOM RT-Dose + PDF + FHIR)", type="primary"):
        with st.spinner("Menghitung distribusi dosis 3D, menyusun grafik cDVH, dan mengemas DICOM RT-Dose..."):
            # 1. Jalankan optimasi SLSQP & rekomendasi MDP Siklus 1
            slsqp = SLSQPDoseOptimizer(profile=prof, n_cycles=int(n_cycles))
            opt_res = slsqp.optimize()

            mdp = AdaptiveMDPPlanner(profile=prof, n_cycles=int(n_cycles))
            mdp.solve_policy()
            mdp1 = mdp.recommend_next_action(1, 0.0, prof.baseline_egfr, 1.0)

            # 2. Bangkitkan / gunakan peta dosis voxel 3D untuk DICOM RT-Dose & cDVH
            bqml_img, ct_img, voi_dict, _ = _create_calibrated_clinical_phantom(voxel_mm=3.0)
            engine = ClinicalDicomDosimetry(target_voxel_mm=3.0)
            kernel_3d = VSVKernelManager.generate_3d_kernel(radionuclide=radionuclide, voxel_mm=3.0, radius_voxels=5)
            resampled_bqml = engine.resample_to_vsv_grid(bqml_img)
            dose_img = engine.compute_3d_voxel_dose(resampled_bqml, prof.t_eff_tumor_h, kernel_3d)

            dose_arr = sitk.GetArrayFromImage(dose_img)
            masks_np = {}
            for v_name, m_img in voi_dict.items():
                resamp = sitk.ResampleImageFilter()
                resamp.SetReferenceImage(dose_img)
                resamp.SetInterpolator(sitk.sitkNearestNeighbor)
                masks_np[v_name] = sitk.GetArrayFromImage(resamp.Execute(m_img)) > 0

            # 3. Hasilkan 3 format keluaran standar klinis
            rtdose_bytes = DicomRTDoseExporter.export_3d_dose_to_dicom_bytes(
                dose_img=dose_img,
                patient_id=patient_id,
                patient_name=patient_name,
                radionuclide=radionuclide,
            )
            pdf_bytes = ClinicalTumorBoardPDFGenerator.build_pdf_bytes(
                patient_id=patient_id,
                patient_name=patient_name,
                radionuclide=radionuclide,
                profile=prof,
                profile_source=source,
                opt_result=opt_res,
                mdp_cycle1_rec=mdp1,
                dose_arr=dose_arr,
                masks_np=masks_np,
            )
            fhir_json = FHIRTheranosticsExporter.build_fhir_r4_bundle(
                patient_id=patient_id,
                patient_name=patient_name,
                radionuclide=radionuclide,
                profile=prof,
                opt_result=opt_res,
            )

            st.session_state["clinical_export_bundle"] = {
                "rtdose_bytes": rtdose_bytes,
                "pdf_bytes": pdf_bytes,
                "fhir_json": fhir_json,
                "timestamp": datetime.now().strftime("%Y%m%d_%H%M"),
            }

    if "clinical_export_bundle" not in st.session_state:
        st.info("Klik tombol di atas untuk menghasilkan berkas DICOM RT-Dose (.dcm), Laporan PDF, dan FHIR JSON.")
        return

    bundle = st.session_state["clinical_export_bundle"]
    ts = bundle["timestamp"]
    st.success("Seluruh berkas standar klinis siap diunduh!")

    d1, d2, d3 = st.columns(3)
    d1.download_button(
        label="⬇️ Unduh Laporan Klinis Tumor Board (.pdf)",
        data=bundle["pdf_bytes"],
        file_name=f"Clinical_Dosimetry_Report_{patient_id}_{ts}.pdf",
        mime="application/pdf",
    )
    d2.download_button(
        label="⬇️ Unduh Peta Dosis 3D DICOM RT-Dose (.dcm)",
        data=bundle["rtdose_bytes"],
        file_name=f"RTDOSE_3D_{patient_id}_{ts}.dcm",
        mime="application/dicom",
    )
    d3.download_button(
        label="⬇️ Unduh HL7 FHIR R4 Bundle (.json)",
        data=bundle["fhir_json"],
        file_name=f"FHIR_R4_Theranostics_{patient_id}_{ts}.json",
        mime="application/fhir+json",
    )
