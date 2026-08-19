from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import shap


def save_shap_summary(model, x_test: pd.DataFrame, output_dir: Path, sample_size: int = 1000) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    sampled_x_test = x_test.sample(n=min(sample_size, len(x_test)), random_state=42)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sampled_x_test)

    plt.figure()
    shap.summary_plot(shap_values, sampled_x_test, plot_type="bar", show=False)
    output_path = output_dir / "shap_summary_bar.png"
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    return output_path

