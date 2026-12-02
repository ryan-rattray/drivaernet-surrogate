"""Loader for the local copies of the DrivAerNet table + authors' split.

Same split as the public repo (verified identical by diff, 2026-11-18).
Local table uses design_id / Cd column names; the feature list and target
match src/common.py in ryan-rattray/drivaernet-surrogate.
"""
import pandas as pd

ID_COL = "design_id"
CD_COL = "Cd"

FEATURES = [
    "B_Ramp_Angle",
    "B_Diffusor_Angle",
    "B_Trunklid_Angle",
    "C_Side_Mirrors_Rotation",
    "D_Rear_Window_Inclination",
    "D_Winscreen_Inclination",
    "C_Side_Mirrors_Translate_X",
    "C_Side_Mirrors_Translate_Z",
    "D_Winscreen_Length",
    "D_Rear_Window_Length",
    "E_A_B_C_Pillar_Thickness",
    "G_Trunklid_Curvature",
    "G_Trunklid_Length",
    "H_Front_Bumper_Curvature",
    "H_Front_Bumper_Length",
    "F_Door_Handles_Thickness",
    "F_Door_Handles_Z_Position",
    "E_Fenders_Arch_Offset",
    "A_Car_Length",
    "F_Door_Handles_X_Position",
    "A_Car_Width",
    "A_Car_Roof_Height",
    "A_Car_Green_House_Angle",
]


def load_frames(data_dir="data"):
    designs = pd.read_csv(f"{data_dir}/designs.csv")
    split = pd.read_csv(f"{data_dir}/split.csv")
    assert not split["design_id"].duplicated().any()
    assert set(split["design_id"]) == set(designs[ID_COL])
    merged = designs.merge(split, on="design_id", how="inner")
    assert len(merged) == len(designs)
    assert len(FEATURES) == 23
    assert all(c in designs.columns for c in FEATURES)
    train_df = merged[merged["split"] == "train"].reset_index(drop=True)
    val_df = merged[merged["split"] == "val"].reset_index(drop=True)
    test_df = merged[merged["split"] == "test"].reset_index(drop=True)
    print(f"train: {len(train_df)}  val: {len(val_df)}  test: {len(test_df)}")
    return train_df, val_df, test_df
