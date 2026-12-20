#!/usr/bin/env python3
"""Assemble the manuscript figures (Figures 1-7) from pipeline outputs.

Example:
    python revision_make_figures.py --main outputs_revision_additive --substitution outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main", default="outputs_revision_additive", help="Main (additive) pipeline output folder")
    parser.add_argument("--substitution", default="outputs_revision_substitution", help="Substitution-regime output folder (for ALE comparison)")
    parser.add_argument("--final-model", default="LR")
    return parser.parse_args()


def panel_grid(images, labels, ncols, out_path, panel_width=5.0):
    nrows = (len(images) + ncols - 1) // ncols
    first = mpimg.imread(images[0])
    aspect = first.shape[0] / first.shape[1]
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_width * ncols, (panel_width * aspect + 0.45) * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, img_path, label in zip(axes.ravel(), images, labels):
        ax.imshow(mpimg.imread(img_path))
        ax.text(0.0, -0.04, label, transform=ax.transAxes, ha="left", va="top", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def ale_comparison(main_dir: Path, sub_dir: Path, out_path: Path):
    main = pd.read_csv(main_dir / "LeakageFree_Approx_ALE.csv")
    sub = pd.read_csv(sub_dir / "LeakageFree_Approx_ALE.csv")
    features = [
        ("JobMobilityRate", "A. Job Mobility Rate"),
        ("SatisfactionIndex", "B. Satisfaction Index"),
        ("PromotionStagnation", "C. Promotion Stagnation"),
        ("RolePayFit", "D. Role Pay Fit"),
        ("EducationRoleFitDeviation", "E. Education-Role Fit"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(10, 11))
    for ax, (feature, label) in zip(axes.ravel(), features):
        for df, name, style in [(main, "Additive regime (main model)", "-o"), (sub, "Substitution regime", "--s")]:
            temp = df[df["Feature"] == feature]
            if not temp.empty:
                ax.plot(temp["Bin_Center_Preprocessed"], temp["ALE"], style, markersize=4, label=name)
        ax.axhline(0, linewidth=0.8, linestyle=":", color="grey")
        ax.set_title(label, loc="left", fontsize=11)
        ax.set_xlabel(f"{feature} (standardised)")
        ax.set_ylabel("Accumulated local effect")
    axes.ravel()[-1].axis("off")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    axes.ravel()[-1].legend(handles, labels, loc="center", fontsize=10, frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def decision_and_gains(main_dir: Path, final_model: str, out_path: Path):
    dca = pd.read_csv(main_dir / "LeakageFree_Decision_Curve.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axes[0]
    for model, style in [(final_model, "-o"), ("Ensemble", "-.D"), ("SVM", "--^"), ("CatBoost", ":s")]:
        temp = dca[dca["Model"] == model]
        if not temp.empty:
            ax.plot(temp["Threshold"], temp["Net_Benefit"], style, markersize=4, label=model)
    ref = dca.drop_duplicates("Threshold")
    ax.plot(ref["Threshold"], ref["Net_Benefit_Treat_All"], color="grey", linestyle="--", label="Flag all employees")
    ax.axhline(0, color="black", linewidth=0.8, label="Flag no employees")
    ax.set_ylim(-0.05, max(0.14, dca["Net_Benefit"].max() + 0.01))
    ax.set_xlabel("Risk threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_title("A. Decision-curve analysis (test set)", loc="left", fontsize=11)
    ax.legend(fontsize=8)
    axes[1].imshow(mpimg.imread(main_dir / "LeakageFree_Cumulative_Gains.png"))
    axes[1].axis("off")
    axes[1].set_title(f"B. Cumulative gains, selected predictor ({final_model}, test set)", loc="left", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    args = parse_args()
    main_dir = Path(args.main)
    out = main_dir / "manuscript_figures"
    out.mkdir(exist_ok=True)

    # Figures 1 and 2 are single pipeline images.
    for src, dst in [
        ("LeakageFree_Permutation_Heatmap_AllModels.png", "Figure1_Permutation_Importance.png"),
        ("LeakageFree_SHAP_Global_Importance.png", "Figure2_SHAP_Global.png"),
    ]:
        img = mpimg.imread(main_dir / src)
        plt.imsave(out / dst, img)

    local = pd.read_csv(main_dir / "LeakageFree_Local_SHAP_Explanations.csv")
    case_risk = local.groupby("Case")["Predicted_Risk"].first().sort_values()
    case_labels = ["A. Low-risk case", "B. Moderate-risk case", "C. High-risk case"]
    panel_grid(
        [main_dir / f"LeakageFree_Local_SHAP_Case_{case}.png" for case in case_risk.index],
        case_labels[: len(case_risk)],
        ncols=3,
        out_path=out / "Figure3_Local_SHAP.png",
    )

    response = [
        ("JobMobilityRate", "A. Job Mobility Rate"),
        ("SatisfactionIndex", "B. Satisfaction Index"),
        ("EducationRoleFitDeviation", "C. Education-Role Fit"),
        ("RolePayFit", "D. Role Pay Fit"),
        ("PromotionStagnation", "E. Promotion Stagnation"),
        ("PromotionPlateauGroup", "F. Plateau Group"),
    ]
    panel_grid(
        [main_dir / f"LeakageFree_Response_Curve_{name}.png" for name, _ in response],
        [label for _, label in response],
        ncols=3,
        out_path=out / "Figure4_Response_Curves.png",
    )

    ale_comparison(main_dir, Path(args.substitution), out / "Figure5_ALE_Additive_vs_Substitution.png")

    panel_grid(
        [main_dir / "LeakageFree_Risk_Space_JobMobilityRate_x_SatisfactionIndex.png",
         main_dir / "LeakageFree_Risk_Space_PromotionStagnation_x_RolePayFit.png"],
        ["A. Job Mobility Rate x Satisfaction Index", "B. Promotion Stagnation x Role Pay Fit"],
        ncols=1,
        out_path=out / "Figure7_Risk_Space.png",
        panel_width=9.0,
    )

    decision_and_gains(main_dir, args.final_model, out / "Figure6_Decision_Curve_and_Gains.png")
    print(f"Figures written to {out.resolve()}")


if __name__ == "__main__":
    main()
