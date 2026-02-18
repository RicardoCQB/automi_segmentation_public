import os
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from scipy import stats, ndimage
from scipy.spatial.distance import cdist
import pydicom
from pathlib import Path

import numpy as np
from surface_distance import compute_surface_distances
from pathlib import Path
from rt_utils import RTStructBuilder

# Set your paths
PREDICTION_ROOT = "C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\AUTOMI File Sharing\\AUTOMI_new_patients_CTV"
CORRECTIONS_ROOT = "C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\AUTOMI File Sharing\\AUTOMI_new_patients_CTV_corrections"
TARGET_STRUCTURE_PRED = "CTV_pred"
TARGET_STRUCTURE_CORR_OPTIONS = ["CTVLNF_NEWGL", "LNFNEWGL", "ctvpred", "CTVLNF_NewGL", "CTV_pred", "CTV_LNFNEWGL"]

# Utility functions
def extract_mask_from_rtstruct(dicom_series_folder, rtstruct_path, target_name):
    rtstruct = RTStructBuilder.create_from(dicom_series_path=dicom_series_folder, rt_struct_path=rtstruct_path)
    available_rois = rtstruct.get_roi_names()
    if target_name not in available_rois:
        raise ValueError(f"Structure '{target_name}' not found.")
    return rtstruct.get_roi_mask_by_name(target_name)

def find_matching_structure(dicom_series_folder, rtstruct_path, name_options):
    rtstruct = RTStructBuilder.create_from(dicom_series_path=dicom_series_folder, rt_struct_path=rtstruct_path)
    available_rois = rtstruct.get_roi_names()
    for name in name_options:
        if name in available_rois:
            return rtstruct.get_roi_mask_by_name(name)
    raise ValueError("No matching structure found.")

def calculate_metrics(mask1, mask2, voxel_spacing=(1.0, 1.0, 1.0)):
    dsc = dice_score(mask1, mask2)
    surface_distances = compute_surface_distances(mask1, mask2, spacing_mm=voxel_spacing)
    distances_gt_to_pred = surface_distances["distances_gt_to_pred"]
    distances_pred_to_gt = surface_distances["distances_pred_to_gt"]
    #hausdorff = max(max(distances_gt_to_pred), max(distances_pred_to_gt))
    hd95 = np.percentile(np.concatenate([distances_gt_to_pred, distances_pred_to_gt]), 95)
    return dsc, hd95

def dice_score(t, p):
    return 2 * np.sum(np.logical_and(t,p))/(np.sum(t) + np.sum(p))

# Main processing function
def main():
    results = []

    prediction_dirs = [f for f in os.listdir(PREDICTION_ROOT) if os.path.isdir(os.path.join(PREDICTION_ROOT, f))]

    for case in prediction_dirs:
        try:

            print(f"Processing case: {case}")

            pred_case_path = os.path.join(PREDICTION_ROOT, case)
            corr_case_path = os.path.join(CORRECTIONS_ROOT, case,'EORTC')

            pred_rtstruct = next(f for f in os.listdir(pred_case_path) if f.endswith(".dcm") and f.startswith(case))
            corr_rtstruct = next(f for f in os.listdir(corr_case_path) if f.endswith(".dcm") and f.startswith("RS"))

            pred_rtstruct_path = os.path.join(pred_case_path, pred_rtstruct)
            corr_rtstruct_path = os.path.join(corr_case_path, corr_rtstruct)

            dicom_files = sorted([f for f in os.listdir(pred_case_path) if f.endswith(".dcm")])
            second_dicom_file = dicom_files[1]
            second_dicom_path = os.path.join(pred_case_path, second_dicom_file)
            ds = pydicom.dcmread(second_dicom_path)
            voxel_spacing = (ds.SliceThickness, ds.PixelSpacing[0], ds.PixelSpacing[1])

            pred_mask = extract_mask_from_rtstruct(pred_case_path, pred_rtstruct_path, TARGET_STRUCTURE_PRED)
            corr_mask = find_matching_structure(corr_case_path, corr_rtstruct_path, TARGET_STRUCTURE_CORR_OPTIONS)
            print(f"pred_mask ndim: {pred_mask.ndim}, shape: {pred_mask.shape}")
            print(f"corr_mask ndim: {corr_mask.ndim}, shape: {corr_mask.shape}")
            print(f"pred_mask dtype: {pred_mask.dtype}")
            print(f"corr_mask dtype: {corr_mask.dtype}")
            pred_mask = np.squeeze(pred_mask)
            corr_mask = np.squeeze(corr_mask)
            dsc, hd = calculate_metrics(pred_mask, corr_mask, voxel_spacing)
            results.append({"Case": case, "DSC": dsc, "HD95": hd})

            print(f"Case: {case} | DSC: {dsc:.4f} | HD95: {hd:.2f}")

        except Exception as e:
            print(f"Failed on case {case}: {str(e)}")

    df = pd.DataFrame(results)

    # Save CSV
    csv_path = "segmentation_metrics_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n📁 Results saved to {csv_path}")

    # Summary statistics
    print("\n=== 📊 Summary Statistics ===")
    for metric in ["DSC", "HD95"]:
        print(f"\n{metric} Statistics:")
        print(f"  Mean: {df[metric].mean():.4f}")
        print(f"  Std Dev: {df[metric].std():.4f}")
        print(f"  Median: {df[metric].median():.4f}")
        print(f"  IQR: {df[metric].quantile(0.75) - df[metric].quantile(0.25):.4f}")
        print(f"  25th percentile: {df[metric].quantile(0.25):.4f}")
        print(f"  75th percentile: {df[metric].quantile(0.75):.4f}")

    # Paired t-test
    dsc_values = df["DSC"].values
    hd_values = df["HD95"].values

    # Use 1 - DSC to match error scale for t-test comparison if needed
    t_stat_dsc, p_value_dsc = ttest_rel(dsc_values, np.ones_like(dsc_values))  # comparing against perfect (1)
    print(f"\n🔬 Paired t-test for DSC (vs. 1.0): t={t_stat_dsc:.4f}, p={p_value_dsc:.4e}")

    t_stat_hd, p_value_hd = ttest_rel(hd_values, np.zeros_like(hd_values))  # comparing against perfect (0)
    print(f"🔬 Paired t-test for HD95 (vs. 0): t={t_stat_hd:.4f}, p={p_value_hd:.4e}")

if __name__ == "__main__":
    main()