"""
03_modelleme.py
1. Hedef: Log_Maas_USD için Baseline (DummyRegressor) + Ridge + Random Forest + Gradient Boosting regresyonu
2. Hedef: Maas_Bandi (Düşük / Orta / Yüksek) sınıflandırması (Accuracy, F1, Confusion Matrix)
3. Özellik önemi ve SHAP açıklamaları (en çok maaş artıran beceriler)
4. En iyi model ve meta verilerin 03_Model/model.joblib olarak kaydedilmesi
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    RandomForestClassifier,
    GradientBoostingClassifier,
)
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VERI_DIR = os.path.join(BASE_DIR, "01_Veri")
MODEL_DIR = os.path.join(BASE_DIR, "03_Model")
FIG_DIR = os.path.join(BASE_DIR, "04_Rapor", "figures")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

CLEAN_PARQUET = os.path.join(VERI_DIR, "so_2025_cleaned.parquet")
MODEL_PATH = os.path.join(MODEL_DIR, "model.joblib")
METRICS_JSON = os.path.join(VERI_DIR, "model_metrics.json")


def eval_regression(name, pipe, X_tr, y_tr, X_te, y_te):
    pipe.fit(X_tr, y_tr)
    pred_log = pipe.predict(X_te)
    rmse_log = float(np.sqrt(mean_squared_error(y_te, pred_log)))
    mae_log = float(mean_absolute_error(y_te, pred_log))
    r2 = float(r2_score(y_te, pred_log))

    # USD ölçeğinde medyan/ortalama hata
    y_usd = np.expm1(y_te)
    pred_usd = np.expm1(pred_log)
    mae_usd = float(mean_absolute_error(y_usd, pred_usd))
    rmse_usd = float(np.sqrt(mean_squared_error(y_usd, pred_usd)))

    return {
        "Model": name,
        "RMSE_log": round(rmse_log, 4),
        "MAE_log": round(mae_log, 4),
        "R2": round(r2, 4),
        "MAE_USD": round(mae_usd, 0),
        "RMSE_USD": round(rmse_usd, 0),
    }, pipe


def main():
    df = pd.read_parquet(CLEAN_PARQUET)

    # Ülke düzeyinde en az 20 gözlemi olan ülkeleri koruyup diğerlerini 'Other' yapalım (genelleme için)
    country_counts = df["Country"].value_counts()
    major_countries = set(country_counts[country_counts >= 20].index)
    df["Country_Model"] = df["Country"].where(df["Country"].isin(major_countries), "Other")

    # Rol düzeyinde en yaygın 15 rol dışındakileri 'Other' yapalım
    role_counts = df["DevType"].value_counts()
    major_roles = set(role_counts.head(15).index)
    df["DevType_Model"] = df["DevType"].fillna("Other").where(df["DevType"].isin(major_roles), "Other")
    df["EdLevel_Model"] = df["EdLevel"].fillna("Unknown")
    df["OrgSize_Model"] = df["OrgSize"].fillna("Unknown")

    cat_cols = ["Country_Model", "DevType_Model", "Remote_Group", "EdLevel_Model", "OrgSize_Model"]
    skill_cols = [c for c in df.columns if c.startswith(("lang_", "db_", "plat_", "web_"))]
    num_cols = ["Exp_Years", "WB_GDP_PCAP_USD", "SGP_Carpani", "AI_User", "AI_Daily"]

    # Eksik WB_GDP_PCAP_USD değerlerini medyanla dolduralım
    df["WB_GDP_PCAP_USD"] = df["WB_GDP_PCAP_USD"].fillna(df["WB_GDP_PCAP_USD"].median())

    feature_cols = cat_cols + num_cols + skill_cols
    X = df[feature_cols].copy()
    y_reg = df["Log_Maas_USD"].to_numpy(dtype=float)
    y_clf = df["Maas_Bandi"].astype(str).to_numpy()

    X_train, X_test, y_reg_tr, y_reg_te, y_clf_tr, y_clf_te = train_test_split(
        X, y_reg, y_clf, test_size=0.20, random_state=42, stratify=df["Region_Group"]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", StandardScaler(), num_cols),
            ("skills", "passthrough", skill_cols),
        ]
    )

    # 1. REGRESYON MODELLERİ
    reg_models = [
        ("Baseline (Medyan)", Pipeline([("prep", preprocessor), ("model", DummyRegressor(strategy="median"))])),
        ("Ridge Regresyon", Pipeline([("prep", preprocessor), ("model", Ridge(alpha=10.0, random_state=42))])),
        ("Random Forest", Pipeline([
            ("prep", preprocessor),
            ("model", RandomForestRegressor(n_estimators=150, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=42))
        ])),
        ("Gradient Boosting", Pipeline([
            ("prep", preprocessor),
            ("model", GradientBoostingRegressor(n_estimators=250, learning_rate=0.06, max_depth=5, subsample=0.85, random_state=42))
        ])),
    ]

    reg_results = []
    fitted_regs = {}
    for name, pipe in reg_models:
        metrics, fitted = eval_regression(name, pipe, X_train, y_reg_tr, X_test, y_reg_te)
        reg_results.append(metrics)
        fitted_regs[name] = fitted
        print(f"[Regresyon] {name:20s} | R2={metrics['R2']:.4f} | RMSE_log={metrics['RMSE_log']:.4f} | MAE_USD=${metrics['MAE_USD']:,.0f}")

    # En iyi regresyon modeli (R2 en yüksek)
    best_reg_row = max(reg_results, key=lambda r: r["R2"])
    best_reg_name = best_reg_row["Model"]
    best_reg_pipe = fitted_regs[best_reg_name]
    print(f"\n>>> En iyi regresyon modeli: {best_reg_name} (R2={best_reg_row['R2']:.4f})")

    # 2. SINIFLANDIRMA MODELLERİ (Maaş Bandı: Düşük / Orta / Yüksek)
    clf_models = [
        ("Baseline (En Sık)", Pipeline([("prep", preprocessor), ("model", DummyClassifier(strategy="most_frequent"))])),
        ("Logistic Regression", Pipeline([("prep", preprocessor), ("model", LogisticRegression(max_iter=1000, random_state=42))])),
        ("Random Forest Clf", Pipeline([
            ("prep", preprocessor),
            ("model", RandomForestClassifier(n_estimators=150, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=42))
        ])),
        ("Gradient Boosting Clf", Pipeline([
            ("prep", preprocessor),
            ("model", GradientBoostingClassifier(n_estimators=80, learning_rate=0.08, max_depth=3, subsample=0.8, random_state=42))
        ])),
    ]

    clf_results = []
    fitted_clfs = {}
    labels_order = ["Düşük", "Orta", "Yüksek"]
    for name, pipe in clf_models:
        pipe.fit(X_train, y_clf_tr)
        pred = pipe.predict(X_test)
        acc = float(accuracy_score(y_clf_te, pred))
        f1_w = float(f1_score(y_clf_te, pred, average="weighted"))
        f1_m = float(f1_score(y_clf_te, pred, average="macro"))
        cm = confusion_matrix(y_clf_te, pred, labels=labels_order).tolist()
        clf_results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "F1_Weighted": round(f1_w, 4),
            "F1_Macro": round(f1_m, 4),
            "Confusion_Matrix": cm,
        })
        fitted_clfs[name] = pipe
        print(f"[Sınıflandırma] {name:22s} | Acc={acc:.4f} | F1_Weighted={f1_w:.4f}")

    best_clf_row = max(clf_results, key=lambda r: r["F1_Weighted"])
    best_clf_name = best_clf_row["Model"]
    best_clf_pipe = fitted_clfs[best_clf_name]
    print(f"\n>>> En iyi sınıflandırma modeli: {best_clf_name} (F1={best_clf_row['F1_Weighted']:.4f})")

    # 3. ÖZELLİK ÖNEMİ VE SHAP ANALİZİ
    prep_fitted = best_reg_pipe.named_steps["prep"]
    reg_estimator = best_reg_pipe.named_steps["model"]
    feature_names = list(prep_fitted.get_feature_names_out())

    # Tree feature importances
    importances = reg_estimator.feature_importances_
    imp_df = pd.DataFrame({"Feature": feature_names, "Importance": importances}).sort_values("Importance", ascending=False)

    # Beceri katsayıları (Ridge üzerinden % maaş etkisi yorumu için)
    ridge_pipe = fitted_regs["Ridge Regresyon"]
    ridge_coefs = ridge_pipe.named_steps["model"].coef_
    ridge_names = list(ridge_pipe.named_steps["prep"].get_feature_names_out())
    skill_effects = []
    for fname, coef in zip(ridge_names, ridge_coefs):
        if fname.startswith("skills__"):
            raw_skill = fname.replace("skills__", "")
            pct_effect = (np.exp(coef) - 1.0) * 100.0
            skill_effects.append({
                "Skill_Col": raw_skill,
                "Ridge_Coef_Log": round(float(coef), 4),
                "Pct_Salary_Effect": round(float(pct_effect), 2),
            })
    skill_effects_df = pd.DataFrame(skill_effects).sort_values("Pct_Salary_Effect", ascending=False)
    print("\n=== EN ÇOK MAAŞ ARTIRAN İLK 12 BECERİ (Ridge Kontrol Edilmiş % Etki) ===")
    print(skill_effects_df.head(12).to_string(index=False))

    # SHAP (TreeExplainer on 500 test samples)
    X_test_trans = prep_fitted.transform(X_test.iloc[:500])
    explainer = shap.TreeExplainer(reg_estimator)
    shap_values = explainer.shap_values(X_test_trans)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_df = pd.DataFrame({
        "Feature": feature_names,
        "Mean_Abs_SHAP": mean_abs_shap
    }).sort_values("Mean_Abs_SHAP", ascending=False)

    print("\n=== EN YÜKSEK SHAP DEĞERİNE SAHİP İLK 15 ÖZELLİK ===")
    print(shap_df.head(15).to_string(index=False))

    # Ülke referans tablosu (Streamlit arayüzü için)
    country_ref = (
        df.groupby("Country")
        .agg(
            N=("ResponseId", "count"),
            Median_USD=("ConvertedCompYearly", "median"),
            Median_SGP=("Maas_SGP", "median"),
            SGP_Carpani=("SGP_Carpani", "first"),
            WB_GDP_PCAP_USD=("WB_GDP_PCAP_USD", "first"),
            Region_Group=("Region_Group", "first"),
        )
        .reset_index()
    )

    # Model paketini kaydetme
    q33, q66 = df["ConvertedCompYearly"].quantile([0.333, 0.667])
    artifact = {
        "reg_model": best_reg_pipe,
        "best_reg_name": best_reg_name,
        "ridge_model": ridge_pipe,
        "clf_model": best_clf_pipe,
        "best_clf_name": best_clf_name,
        "feature_cols": feature_cols,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "skill_cols": skill_cols,
        "major_countries": sorted(list(major_countries)),
        "major_roles": sorted(list(major_roles)),
        "ed_levels": sorted(df["EdLevel_Model"].unique().tolist()),
        "org_sizes": sorted(df["OrgSize_Model"].unique().tolist()),
        "band_thresholds": {"low_max": float(q33), "mid_max": float(q66)},
        "country_ref": country_ref,
        "skill_effects": skill_effects_df,
        "shap_top": shap_df.head(25),
        "reg_results": reg_results,
        "clf_results": clf_results,
    }
    joblib.dump(artifact, MODEL_PATH, compress=3)
    print(f"\nModel paketi kaydedildi: {MODEL_PATH} ({os.path.getsize(MODEL_PATH)/1024/1024:.2f} MB)")

    metrics_out = {
        "reg_results": reg_results,
        "best_reg_name": best_reg_name,
        "clf_results": clf_results,
        "best_clf_name": best_clf_name,
        "labels_order": labels_order,
        "top_tree_importances": imp_df.head(20).to_dict(orient="records"),
        "top_shap_features": shap_df.head(20).to_dict(orient="records"),
        "top_skill_effects": skill_effects_df.head(20).to_dict(orient="records"),
        "bottom_skill_effects": skill_effects_df.tail(10).to_dict(orient="records"),
    }
    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, ensure_ascii=False, indent=2)
    print(f"Metrikler kaydedildi: {METRICS_JSON}")


if __name__ == "__main__":
    main()
