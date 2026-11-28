import io
import os
import tempfile
import zipfile
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import (
    binary_closing,
    binary_opening,
    center_of_mass,
    gaussian_filter,
    label,
)
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from stage3_streamlit_ui import _create_calibrated_clinical_phantom


class ZeroClickVOISegmenter:
    """
    Mesin Segmentasi Otomatis 3D (Zero-Click VOI) untuk Pencitraan SPECT/PET-CT:
      1. Tumor Target: Ambang Adaptif EANM / Nestle (41% SUV_max terkoreksi latar)
      2. Ginjal Kiri & Kanan: Hibrida Koridor Retroperitoneal CT (HU) + Serapan Korteks
      3. Hepar: Segmentasi Parenkim Kuadran Kanan Atas (HU + eksklusi OAR/Tumor)
    """

    @staticmethod
    def _keep_largest_component(mask: np.ndarray) -> np.ndarray:
        lbl, n_comp = label(mask)
        if n_comp == 0:
            return mask
        sizes = [int(np.sum(lbl == i)) for i in range(1, n_comp + 1)]
        best_id = int(np.argmax(sizes)) + 1
        return lbl == best_id

    @staticmethod
    def compute_dice_score(gt_mask: np.ndarray, pred_mask: np.ndarray) -> float:
        """Menghitung Dice Similarity Coefficient (DSC) untuk validasi akurasi segmentasi."""
        gt = gt_mask > 0
        pred = pred_mask > 0
        inter = int(np.sum(gt & pred))
        denom = int(np.sum(gt)) + int(np.sum(pred))
        return round((2.0 * inter / denom), 4) if denom > 0 else 0.0

    def segment_volumes(
        self,
        emission_img: sitk.Image,
        ct_img: Optional[sitk.Image] = None,
        eanm_beta: float = 0.41,
        min_lesion_ml: float = 0.5,
        smoothing_sigma: float = 0.7,
    ) -> Dict[str, sitk.Image]:
        """
        Menghasilkan kamus mask biner SimpleITK ('Tumor Target', 'Ginjal Kiri (OAR)',
        'Ginjal Kanan (OAR)', 'Hepar (OAR)') yang selaras dengan geometri `emission_img`.
        """
        em_arr = sitk.GetArrayFromImage(emission_img).astype(np.float32)
        spacing = emission_img.GetSpacing()  # (dx, dy, dz) dalam mm
        voxel_vol_ml = (spacing[0] * spacing[1] * spacing[2]) / 1000.0
        nz, ny, nx = em_arr.shape

        # Selaraskan CT ke grid emisi jika tersedia
        if ct_img is not None:
            resampler = sitk.ResampleImageFilter()
            resampler.SetReferenceImage(emission_img)
            resampler.SetInterpolator(sitk.sitkLinear)
            ct_aligned = resampler.Execute(ct_img)
            ct_arr = sitk.GetArrayFromImage(ct_aligned).astype(np.float32)
            body_mask = ct_arr > -450.0
        else:
            ct_arr = None
            body_mask = em_arr > (0.05 * float(np.percentile(em_arr, 95)))

        if not np.any(body_mask):
            body_mask = np.ones_like(em_arr, dtype=bool)

        smooth_em = gaussian_filter(em_arr, sigma=smoothing_sigma)
        max_act = float(np.max(smooth_em))
        bg_act = float(np.percentile(smooth_em[body_mask], 50))

        # 1. Segmentasi Tumor Fungsional (EANM / Nestle Adaptive Thresholding)
        thresh_tumor = eanm_beta * max_act + (1.0 - eanm_beta) * bg_act
        raw_tumor = binary_closing(smooth_em >= thresh_tumor, iterations=1)
        labeled_t, n_t = label(raw_tumor)
        tumor_mask = np.zeros_like(raw_tumor, dtype=bool)
        for cid in range(1, n_t + 1):
            comp = labeled_t == cid
            if np.sum(comp) * voxel_vol_ml >= min_lesion_ml:
                tumor_mask |= comp

        # 2. Lokalisasi Anatomis Tulang Belakang untuk Kerangka Koordinat OAR
        if ct_arr is not None and np.any(ct_arr > 250.0):
            _, y_spine, x_spine = center_of_mass(ct_arr > 250.0)
        else:
            _, y_spine, x_spine = center_of_mass(body_mask)
            y_spine += ny * 0.22

        _, y_idx, x_idx = np.ogrid[:nz, :ny, :nx]
        lat_min = max(3.0, 12.0 / max(spacing[0], 1.0))
        lat_max = max(14.0, 66.0 / max(spacing[0], 1.0))
        ap_min = max(2.0, 3.0 / max(spacing[1], 1.0))
        ap_max = max(12.0, 50.0 / max(spacing[1], 1.0))

        left_corridor = (
            (x_idx > x_spine + lat_min)
            & (x_idx < x_spine + lat_max)
            & (y_idx >= y_spine - ap_max)
            & (y_idx <= y_spine - ap_min)
            & body_mask
        )
        right_corridor = (
            (x_idx < x_spine - lat_min)
            & (x_idx > x_spine - lat_max)
            & (y_idx >= y_spine - ap_max)
            & (y_idx <= y_spine - ap_min)
            & body_mask
        )

        soft_hu = ((ct_arr >= 15.0) & (ct_arr <= 90.0)) if ct_arr is not None else body_mask

        def _extract_kidney(corridor: np.ndarray) -> np.ndarray:
            cand = corridor & soft_hu & (~tumor_mask)
            if not np.any(cand):
                return np.zeros_like(corridor, dtype=bool)
            local_peak = float(np.percentile(smooth_em[cand], 98))
            thresh_k = 0.45 * local_peak + 0.55 * bg_act
            raw_k = cand & (smooth_em >= thresh_k)
            cleaned = binary_closing(binary_opening(raw_k, iterations=1), iterations=1)
            return self._keep_largest_component(cleaned)

        kidney_l_mask = _extract_kidney(left_corridor)
        kidney_r_mask = _extract_kidney(right_corridor)

        # 3. Segmentasi Hepar (Kuadran Kanan Atas)
        ruq_corridor = (x_idx < x_spine - 2.0) & (y_idx < y_spine - 5.0) & body_mask
        if ct_arr is not None:
            liver_tissue = (ct_arr >= 45.0) & (ct_arr <= 85.0)
        else:
            liver_tissue = smooth_em >= (1.4 * bg_act)

        liver_cand = ruq_corridor & liver_tissue & (~kidney_r_mask) & (~tumor_mask)
        liver_mask = self._keep_largest_component(
            binary_closing(binary_opening(liver_cand, iterations=1), iterations=1)
        )

        def _to_sitk_mask(arr: np.ndarray) -> sitk.Image:
            img = sitk.GetImageFromArray(arr.astype(np.uint8))
            img.CopyInformation(emission_img)
            return img

        return {
            "Tumor Target": _to_sitk_mask(tumor_mask),
            "Ginjal Kiri (OAR)": _to_sitk_mask(kidney_l_mask),
            "Ginjal Kanan (OAR)": _to_sitk_mask(kidney_r_mask),
            "Hepar (OAR)": _to_sitk_mask(liver_mask),
        }

    @staticmethod
    def export_masks_to_zip(voi_dict: Dict[str, sitk.Image]) -> bytes:
        """Mengemas seluruh mask VOI otomatis ke dalam arsip ZIP berisi file .nii.gz."""
        buf = io.BytesIO()
        with tempfile.TemporaryDirectory() as tmpdir:
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for name, mask_img in voi_dict.items():
                    safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
                    nii_path = os.path.join(tmpdir, f"{safe_name}.nii.gz")
                    sitk.WriteImage(mask_img, nii_path)
                    zf.write(nii_path, arcname=f"{safe_name}.nii.gz")
        buf.seek(0)
        return buf.getvalue()


def _plot_segmentation_preview(
    em_arr: np.ndarray,
    ct_arr: Optional[np.ndarray],
    voi_dict: Dict[str, sitk.Image],
    z_idx: int,
) -> go.Figure:
    """Menampilkan irisan Axial CT & SPECT/PET dengan kontur VOI otomatis."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(f"Anatomi CT + Kontur OAR (Z={z_idx})", f"Emisi SPECT/PET + Kontur VOI (Z={z_idx})"),
        horizontal_spacing=0.06,
    )

    bg_left = ct_arr[z_idx, :, :] if ct_arr is not None else (em_arr[z_idx, :, :] / 1000.0)
    bg_right = em_arr[z_idx, :, :] / 1000.0

    fig.add_trace(go.Heatmap(z=bg_left, colorscale="Gray", showscale=False), row=1, col=1)
    fig.add_trace(
        go.Heatmap(z=bg_right, colorscale="Viridis", colorbar=dict(title="kBq/mL", len=0.85)),
        row=1,
        col=2,
    )

    colors = {
        "Tumor Target": "#FF2E63",
        "Ginjal Kiri (OAR)": "#08D9D6",
        "Ginjal Kanan (OAR)": "#00ADB5",
        "Hepar (OAR)": "#F9ED69",
    }

    for voi_name, mask_img in voi_dict.items():
        mask_2d = sitk.GetArrayFromImage(mask_img)[z_idx, :, :] > 0
        if np.any(mask_2d):
            for col_i in (1, 2):
                fig.add_trace(
                    go.Contour(
                        z=mask_2d.astype(float),
                        contours=dict(start=0.5, end=0.5, size=1, coloring="none"),
                        line=dict(color=colors.get(voi_name, "#FFFFFF"), width=2.5),
                        showscale=False,
                        name=voi_name,
                        showlegend=(col_i == 1),
                    ),
                    row=1,
                    col=col_i,
                )

    fig.update_yaxes(autorange="reversed", showticklabels=False)
    fig.update_xaxes(showticklabels=False)
    fig.update_layout(
        height=430,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1.0),
    )
    return fig


def render_tab_auto_voi() -> None:
    """Komponen antarmuka Streamlit untuk Segmentasi VOI Otomatis (Zero-Click)."""
    st.header("Tahap 6 (Ekspansi 2): Segmentasi Organ & Tumor Otomatis (Zero-Click VOI)")
    st.write(
        "Ekstraksi kontur 3D **Tumor Target**, **Ginjal Bilateral**, dan **Hepar** secara otomatis "
        "dari citra SPECT/PET-CT menggunakan ambang adaptif EANM & lokalisasi anatomis CT tanpa perlu "
        "menggambar ROI secara manual."
    )

    c1, c2, c3 = st.columns(3)
    eanm_beta = c1.slider("Ambang Adaptif Tumor EANM (β × SUV_max)", 0.30, 0.60, 0.41, 0.01)
    min_vol_ml = c2.number_input("Volume Lesi Minimum (mL)", 0.1, 10.0, 0.5, 0.1)
    sigma_smooth = c3.slider("Gaussian Smoothing (σ voxel)", 0.0, 1.5, 0.7, 0.1)

    bqml_img, ct_img, gt_vois, metadata = _create_calibrated_clinical_phantom(
        voxel_mm=3.0,
        tumor_activity_kbq_ml=185.0,
        kidney_activity_kbq_ml=45.0,
        liver_activity_kbq_ml=18.0,
    )

    segmenter = ZeroClickVOISegmenter()
    pred_vois = segmenter.segment_volumes(
        emission_img=bqml_img,
        ct_img=ct_img,
        eanm_beta=eanm_beta,
        min_lesion_ml=min_vol_ml,
        smoothing_sigma=sigma_smooth,
    )

    # Tabel Validasi Volume & Dice Similarity Coefficient (DSC)
    spacing = bqml_img.GetSpacing()
    vox_ml = (spacing[0] * spacing[1] * spacing[2]) / 1000.0
    rows = []
    for name, pred_img in pred_vois.items():
        pred_arr = sitk.GetArrayFromImage(pred_img) > 0
        gt_arr = sitk.GetArrayFromImage(gt_vois[name]) > 0
        dsc = segmenter.compute_dice_score(gt_arr, pred_arr)
        rows.append(
            {
                "Struktur Anatomis / Lesi": name,
                "Volume Ground-Truth (mL)": round(float(np.sum(gt_arr) * vox_ml), 2),
                "Volume Auto-Seg (mL)": round(float(np.sum(pred_arr) * vox_ml), 2),
                "Dice Similarity (DSC)": dsc,
                "Status Validasi": "Sangat Baik (DSC >= 0.90)" if dsc >= 0.90 else "Perlu Tinjauan",
            }
        )

    st.subheader("Validasi Akurasi Segmentasi 3D (Dice Similarity Coefficient)")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    col_btn1, col_btn2 = st.columns(2)
    if col_btn1.button("Kirim Mask VOI Otomatis ke Tahap 3 (Konvolusi VSV 3D)", type="primary"):
        st.session_state["auto_voi_bundle"] = {
            "bqml_img": bqml_img,
            "ct_img": ct_img,
            "voi_dict": pred_vois,
            "metadata": metadata,
        }
        st.success("Mask VOI otomatis berhasil disimpan ke sesi dan siap dikonvolusi pada Tab Tahap 3!")

    zip_bytes = segmenter.export_masks_to_zip(pred_vois)
    col_btn2.download_button(
        label="⬇️ Unduh Seluruh Mask VOI (.nii.gz dalam ZIP)",
        data=zip_bytes,
        file_name="AutoSeg_VOI_Masks_NIfTI.zip",
        mime="application/zip",
    )

    em_arr = sitk.GetArrayFromImage(bqml_img)
    ct_arr = sitk.GetArrayFromImage(ct_img) if ct_img is not None else None
    z_slice = st.slider("Pilih Irisan Axial untuk Inspeksi Kontur (Z)", 0, em_arr.shape[0] - 1, 24)
    st.plotly_chart(_plot_segmentation_preview(em_arr, ct_arr, pred_vois, z_slice), use_container_width=True)
