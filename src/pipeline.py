from pathlib import Path
from data import load_dataset, prepare_xy, split_data
from modeling import evaluations_to_dataframe, run_all_models
from preprocessing import apply_domain_transformations, fit_transform_preprocessor


def run_pipeline(
    csv_path: Path,
    output_dir: Path,
    run_hyperopt: bool = False,
    save_shap: bool = False,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_dataset(csv_path)
    x, y = prepare_xy(raw_df)
    x_train, x_test, y_train, y_test = split_data(x, y)
    x_train_rules, x_test_rules = apply_domain_transformations(x_train, x_test)
    x_train_t, x_test_t, _ = fit_transform_preprocessor(x_train_rules, x_test_rules)

    evaluations, artifacts = run_all_models(
        x_train=x_train_t,
        y_train=y_train,
        x_test=x_test_t,
        y_test=y_test,
        run_hyperopt=run_hyperopt,
    )
    results_df = evaluations_to_dataframe(evaluations)

    results_csv = output_dir / "model_results.csv"
    results_md = output_dir / "model_results.md"
    results_df.to_csv(results_csv, index=False)
    results_md.write_text(results_df.to_markdown(index=False), encoding="utf-8")
    print(results_df.to_markdown(index=False))
    print(f"\nSaved: {results_csv}")
    print(f"Saved: {results_md}")

    if save_shap:
        from explainability import save_shap_summary

        if "best_xgb_model" not in artifacts:
            raise RuntimeError("No XGBoost model available for SHAP export.")
        shap_image = save_shap_summary(
            model=artifacts["best_xgb_model"],
            x_test=x_test_t,
            output_dir=output_dir,
        )
        print(f"Saved: {shap_image}")
