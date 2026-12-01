"""
02_kesifsel_analiz.py
Türkiye vs Avrupa ve benzer gelirli ülkeler karşılaştırması, deneyim/rol/uzaktan
çalışma kırılımları, Türkiye uzaktan çalışma primi ve YZ kullanımı–maaş analizi.
Sonuçları özet JSON/CSV ve Plotly HTML grafikleri olarak kaydeder.
"""

import os
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VERI_DIR = os.path.join(BASE_DIR, "01_Veri")
FIG_DIR = os.path.join(BASE_DIR, "04_Rapor", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

CLEAN_PARQUET = os.path.join(VERI_DIR, "so_2025_cleaned.parquet")
SUMMARY_JSON = os.path.join(VERI_DIR, "eda_summary.json")


def main():
    df = pd.read_parquet(CLEAN_PARQUET)
    summary = {}

    # 1. Bölgesel Karşılaştırma (Nominal USD & SGP Int$)
    reg_stats = (
        df.groupby("Region_Group")
        .agg(
            Kisi_Sayisi=("ResponseId", "count"),
            Medyan_USD=("ConvertedCompYearly", "median"),
            Ortalama_USD=("ConvertedCompYearly", "mean"),
            Q25_USD=("ConvertedCompYearly", lambda s: s.quantile(0.25)),
            Q75_USD=("ConvertedCompYearly", lambda s: s.quantile(0.75)),
            Medyan_SGP=("Maas_SGP", "median"),
            Ortalama_SGP=("Maas_SGP", "mean"),
        )
        .reset_index()
        .sort_values("Medyan_USD", ascending=False)
    )
    print("=== 1. BÖLGESEL KARŞILAŞTIRMA ===")
    print(reg_stats.to_string(index=False))
    summary["region_stats"] = reg_stats.to_dict(orient="records")

    fig_reg = px.bar(
        reg_stats.melt(id_vars="Region_Group", value_vars=["Medyan_USD", "Medyan_SGP"],
                       var_name="Olcut", value_name="Maas"),
        x="Region_Group", y="Maas", color="Olcut", barmode="group",
        title="Bölgelere Göre Medyan Yıllık Maaş: Nominal USD vs. SGP (Uluslararası $)",
        labels={"Region_Group": "Bölge Grubu", "Maas": "Medyan Yıllık Maaş", "Olcut": "Ölçüt"},
        template="plotly_white",
    )
    fig_reg.write_html(os.path.join(FIG_DIR, "01_bolgesel_karsilastirma.html"))

    # 2. Türkiye vs Seçili Avrupa ve Benzer Gelirli Ülkeler
    compare_countries = [
        "Turkey", "Poland", "Romania", "Brazil", "Mexico",
        "Spain", "Germany", "United Kingdom of Great Britain and Northern Ireland",
        "Netherlands", "United States of America"
    ]
    c_df = df[df["Country"].isin(compare_countries)].copy()
    short_names = {
        "United Kingdom of Great Britain and Northern Ireland": "United Kingdom",
        "United States of America": "USA",
    }
    c_df["Country_Short"] = c_df["Country"].replace(short_names)
    c_stats = (
        c_df.groupby("Country_Short")
        .agg(N=("ResponseId", "count"), Medyan_USD=("ConvertedCompYearly", "median"), Medyan_SGP=("Maas_SGP", "median"))
        .reset_index()
        .sort_values("Medyan_USD")
    )
    print("\n=== 2. ÜLKE KARŞILAŞTIRMASI ===")
    print(c_stats.to_string(index=False))
    summary["country_stats"] = c_stats.to_dict(orient="records")

    fig_c = px.bar(
        c_stats, y="Country_Short", x="Medyan_USD", orientation="h",
        color="Medyan_SGP", color_continuous_scale="Viridis",
        title="Ülkelere Göre Medyan Yıllık Maaş (Nominal USD ve SGP Renk Ölçeği)",
        labels={"Country_Short": "Ülke", "Medyan_USD": "Medyan Nominal USD", "Medyan_SGP": "Medyan SGP (Int$)"},
        template="plotly_white",
    )
    fig_c.write_html(os.path.join(FIG_DIR, "02_ulke_karsilastirmasi.html"))

    # 3. Deneyim Kırılımı (Türkiye vs Avrupa)
    df["Exp_Band"] = pd.cut(
        df["Exp_Years"],
        bins=[-0.1, 2, 5, 10, 55],
        labels=["0-2 Yıl (Junior)", "3-5 Yıl (Mid)", "6-10 Yıl (Senior)", "10+ Yıl (Lead/Staff)"]
    ).astype(str)

    tr_eu = df[df["Region_Group"].isin(["Türkiye", "Avrupa (Batı/Kuzey)", "Avrupa (Doğu/Güney)", "Benzer Gelirli Ülkeler"])].copy()
    exp_stats = (
        tr_eu.groupby(["Region_Group", "Exp_Band"])
        .agg(N=("ResponseId", "count"), Medyan_USD=("ConvertedCompYearly", "median"), Medyan_SGP=("Maas_SGP", "median"))
        .reset_index()
    )
    print("\n=== 3. DENEYİM KIRILIMI (TÜRKİYE vs AVRUPA/BENZER) ===")
    print(exp_stats[exp_stats["Region_Group"] == "Türkiye"].to_string(index=False))
    summary["exp_stats_tr"] = exp_stats[exp_stats["Region_Group"] == "Türkiye"].to_dict(orient="records")

    fig_exp = px.line(
        exp_stats, x="Exp_Band", y="Medyan_USD", color="Region_Group", markers=True,
        category_orders={"Exp_Band": ["0-2 Yıl (Junior)", "3-5 Yıl (Mid)", "6-10 Yıl (Senior)", "10+ Yıl (Lead/Staff)"]},
        title="Deneyim Düzeyine Göre Medyan Maaş Eğrisi (USD)",
        labels={"Exp_Band": "Deneyim Seviyesi", "Medyan_USD": "Medyan Maaş (USD)", "Region_Group": "Bölge"},
        template="plotly_white",
    )
    fig_exp.write_html(os.path.join(FIG_DIR, "03_deneyim_kirilimi.html"))

    # 4. Kıdemli (Senior: Exp_Years >= 5) Geliştiriciler İçin Ücret Bandı Analizi (Türkiye & Avrupa)
    senior_tr = df[(df["Country"] == "Turkey") & (df["Exp_Years"] >= 5)].copy()
    senior_eu_east = df[(df["Region_Group"] == "Avrupa (Doğu/Güney)") & (df["Exp_Years"] >= 5)]
    senior_eu_west = df[(df["Region_Group"] == "Avrupa (Batı/Kuzey)") & (df["Exp_Years"] >= 5)]
    senior_tr_remote = senior_tr[senior_tr["Remote_Group"] == "Remote"]
    senior_tr_onsite = senior_tr[senior_tr["Remote_Group"].isin(["In-person", "Hybrid"])]

    senior_summary = {
        "TR_Senior_N": int(len(senior_tr)),
        "TR_Senior_Median_USD": float(senior_tr["ConvertedCompYearly"].median()),
        "TR_Senior_Q25_USD": float(senior_tr["ConvertedCompYearly"].quantile(0.25)),
        "TR_Senior_Q75_USD": float(senior_tr["ConvertedCompYearly"].quantile(0.75)),
        "TR_Senior_P80_USD": float(senior_tr["ConvertedCompYearly"].quantile(0.80)),
        "TR_Senior_Remote_N": int(len(senior_tr_remote)),
        "TR_Senior_Remote_Median_USD": float(senior_tr_remote["ConvertedCompYearly"].median()) if len(senior_tr_remote) else None,
        "TR_Senior_OnsiteHybrid_N": int(len(senior_tr_onsite)),
        "TR_Senior_OnsiteHybrid_Median_USD": float(senior_tr_onsite["ConvertedCompYearly"].median()) if len(senior_tr_onsite) else None,
        "EU_East_Senior_Median_USD": float(senior_eu_east["ConvertedCompYearly"].median()),
        "EU_West_Senior_Median_USD": float(senior_eu_west["ConvertedCompYearly"].median()),
        "TR_Senior_Median_SGP": float(senior_tr["Maas_SGP"].median()),
        "EU_West_Senior_Median_SGP": float(senior_eu_west["Maas_SGP"].median()),
    }
    print("\n=== 4. KIDEMLİ (5+ YIL) GELİŞTİRİCİ ÜCRET BANDI ANALİZİ ===")
    for k, v in senior_summary.items():
        print(f"  {k}: {v:,.1f}" if isinstance(v, float) else f"  {k}: {v}")
    summary["senior_summary"] = senior_summary

    # 5. Rol Kırılımı (En yaygın 8 rol)
    top_roles = df["DevType"].value_counts().head(8).index.tolist()
    role_df = df[df["DevType"].isin(top_roles)]
    role_stats = (
        role_df.groupby("DevType")
        .agg(N=("ResponseId", "count"), Medyan_USD=("ConvertedCompYearly", "median"), Medyan_SGP=("Maas_SGP", "median"))
        .reset_index()
        .sort_values("Medyan_USD", ascending=True)
    )
    fig_role = px.bar(
        role_stats, y="DevType", x="Medyan_USD", orientation="h",
        title="En Yaygın 8 Geliştirici Rolüne Göre Küresel Medyan Maaş (USD)",
        labels={"DevType": "Rol", "Medyan_USD": "Medyan Maaş (USD)"},
        template="plotly_white",
    )
    fig_role.write_html(os.path.join(FIG_DIR, "04_rol_kirilimi.html"))
    summary["role_stats"] = role_stats.to_dict(orient="records")

    # 6. ÖZGÜN SORU 1: Türkiye'de ve Küreselde Uzaktan Çalışma Primi
    tr_remote_stats = (
        df[df["Country"] == "Turkey"]
        .groupby("Remote_Group")
        .agg(N=("ResponseId", "count"), Medyan_USD=("ConvertedCompYearly", "median"), Ortalama_USD=("ConvertedCompYearly", "mean"))
        .reset_index()
    )
    global_remote_stats = (
        df.groupby("Remote_Group")
        .agg(N=("ResponseId", "count"), Medyan_USD=("ConvertedCompYearly", "median"), Ortalama_USD=("ConvertedCompYearly", "mean"))
        .reset_index()
    )
    print("\n=== 5. TÜRKİYE UZAKTAN ÇALIŞMA PRİMİ ===")
    print(tr_remote_stats.to_string(index=False))
    summary["tr_remote_stats"] = tr_remote_stats.to_dict(orient="records")
    summary["global_remote_stats"] = global_remote_stats.to_dict(orient="records")

    fig_rem = px.box(
        df[df["Country"] == "Turkey"], x="Remote_Group", y="ConvertedCompYearly", color="Remote_Group",
        title="Türkiye'de Çalışma Düzenine Göre Yıllık Maaş Dağılımı (USD)",
        labels={"Remote_Group": "Çalışma Düzeni", "ConvertedCompYearly": "Yıllık Maaş (USD)"},
        template="plotly_white",
    )
    fig_rem.write_html(os.path.join(FIG_DIR, "05_turkiye_uzaktan_calisma.html"))

    # 7. ÖZGÜN SORU 2: Yapay Zeka Araçları Kullanımı ve Maaş İlişkisi
    ai_global = (
        df[df["AISelect"].notna()]
        .groupby("AISelect")
        .agg(N=("ResponseId", "count"), Medyan_USD=("ConvertedCompYearly", "median"), Medyan_Exp=("Exp_Years", "median"))
        .reset_index()
        .sort_values("Medyan_USD", ascending=False)
    )
    ai_tr = (
        df[df["Country"] == "Turkey"]
        .groupby("AI_User")
        .agg(N=("ResponseId", "count"), Medyan_USD=("ConvertedCompYearly", "median"))
        .reset_index()
    )
    print("\n=== 6. YAPAY ZEKA KULLANIMI VE MAAŞ (KÜRESEL) ===")
    print(ai_global.to_string(index=False))
    print("\n=== TÜRKİYE YZ KULLANIMI (0=Hayır, 1=Evet) ===")
    print(ai_tr.to_string(index=False))
    summary["ai_global"] = ai_global.to_dict(orient="records")
    summary["ai_tr"] = ai_tr.to_dict(orient="records")

    fig_ai = px.bar(
        ai_global, x="AISelect", y="Medyan_USD", color="Medyan_USD",
        title="Yapay Zeka Araçları Kullanım Sıklığına Göre Küresel Medyan Maaş (USD)",
        labels={"AISelect": "YZ Kullanım Durumu", "Medyan_USD": "Medyan Maaş (USD)"},
        template="plotly_white",
    )
    fig_ai.write_html(os.path.join(FIG_DIR, "06_yapay_zeka_maas.html"))

    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nEDA özeti ve 6 Plotly grafiği kaydedildi: {SUMMARY_JSON}")


if __name__ == "__main__":
    main()
