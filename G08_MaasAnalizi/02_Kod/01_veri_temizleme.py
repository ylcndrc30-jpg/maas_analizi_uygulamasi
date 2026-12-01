"""
01_veri_temizleme.py
Stack Overflow 2025 anket verisini temizler, Dünya Bankası SGP/GSYİH verisiyle
zenginleştirir, çoklu seçim sütunlarını ikili (0/1) değişkenlere dönüştürür
ve her adımda elenen satır sayılarını kaydeder.
"""

import os
import re
import numpy as np
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VERI_DIR = os.path.join(BASE_DIR, "01_Veri")

RAW_2025 = os.path.join(VERI_DIR, "so_survey_2025.csv")
WB_PATH = os.path.join(VERI_DIR, "world_bank_indicators.csv")
CLEAN_PARQUET = os.path.join(VERI_DIR, "so_2025_cleaned.parquet")
CLEAN_LOG = os.path.join(VERI_DIR, "cleaning_log.csv")

SO_TO_WB = {
    "United States of America": "United States",
    "United Kingdom of Great Britain and Northern Ireland": "United Kingdom",
    "Czech Republic": "Czechia",
    "Turkey": "Turkiye",
    "Slovakia": "Slovak Republic",
    "Iran, Islamic Republic of...": "Iran, Islamic Rep.",
    "Egypt": "Egypt, Arab Rep.",
    "Hong Kong (S.A.R.)": "Hong Kong SAR, China",
    "Venezuela, Bolivarian Republic of...": "Venezuela, RB",
    "South Korea": "Korea, Rep.",
    "Republic of Korea": "Korea, Rep.",
    "North Korea": "Korea, Dem. People's Rep.",
    "Russia": "Russian Federation",
    "Viet Nam": "Viet Nam",
    "Vietnam": "Viet Nam",
    "Taiwan": "Taiwan, China",
    "Republic of Moldova": "Moldova",
    "United Republic of Tanzania": "Tanzania",
    "Bolivia": "Bolivia",
    "Bosnia and Herzegovina": "Bosnia and Herzegovina",
    "North Macedonia": "North Macedonia",
    "Syrian Arab Republic": "Syrian Arab Republic",
    "Congo, Republic of the...": "Congo, Rep.",
    "Democratic Republic of the Congo": "Congo, Dem. Rep.",
    "Kyrgyzstan": "Kyrgyz Republic",
    "Lao People's Democratic Republic": "Lao PDR",
    "Yemen": "Yemen, Rep.",
    "Palestine": "West Bank and Gaza",
}

WEST_NORTH_EUROPE = {
    "Germany", "United Kingdom of Great Britain and Northern Ireland", "France",
    "Netherlands", "Sweden", "Switzerland", "Norway", "Denmark", "Finland",
    "Belgium", "Austria", "Ireland", "Spain", "Italy", "Portugal",
    "Luxembourg", "Iceland", "Malta", "Cyprus"
}

EAST_SOUTH_EUROPE = {
    "Poland", "Romania", "Czech Republic", "Ukraine", "Hungary", "Greece",
    "Bulgaria", "Serbia", "Croatia", "Slovakia", "Lithuania", "Estonia",
    "Latvia", "Slovenia", "Bosnia and Herzegovina", "North Macedonia",
    "Albania", "Republic of Moldova", "Montenegro", "Georgia", "Armenia"
}

SIMILAR_INCOME_PEERS = {
    "Brazil", "Mexico", "Argentina", "Colombia", "Chile", "Malaysia",
    "Thailand", "South Africa", "Costa Rica", "Uruguay", "Peru",
    "Romania", "Bulgaria", "Serbia", "China", "Kazakhstan"
}


def parse_years(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if s == "Less than 1 year":
        return 0.5
    if s == "More than 50 years":
        return 51.0
    try:
        return float(s)
    except ValueError:
        return np.nan


def simplify_remote(val):
    if pd.isna(val):
        return "Bilinmiyor"
    s = str(val)
    if s == "Remote":
        return "Remote"
    if s == "In-person":
        return "In-person"
    if "Hybrid" in s or "Your choice" in s:
        return "Hybrid"
    return "Bilinmiyor"


def assign_region(country):
    if country == "Turkey":
        return "Türkiye"
    if country in WEST_NORTH_EUROPE:
        return "Avrupa (Batı/Kuzey)"
    if country in EAST_SOUTH_EUROPE:
        return "Avrupa (Doğu/Güney)"
    if country in {"United States of America", "Canada"}:
        return "Kuzey Amerika"
    if country in SIMILAR_INCOME_PEERS:
        return "Benzer Gelirli Ülkeler"
    return "Diğer"


def encode_multiselect(df, col, prefix, top_n=15):
    series = df[col].fillna("").astype(str)
    counts = {}
    for row in series:
        if not row:
            continue
        for item in row.split(";"):
            item = item.strip()
            if item:
                counts[item] = counts.get(item, 0) + 1
    top_items = [k for k, _ in sorted(counts.items(), key=lambda x: -x[1])[:top_n]]
    new_cols = {}
    for item in top_items:
        safe = re.sub(r"[^a-zA-Z0-9]+", "_", item).strip("_")
        col_name = f"{prefix}_{safe}"
        # Tam eşleşme için ; sarmalı kontrol
        pattern = f"(?:^|;){re.escape(item)}(?:;|$)"
        new_cols[col_name] = series.str.contains(pattern, regex=True).astype(np.int8)
    return pd.DataFrame(new_cols, index=df.index), top_items


def main():
    log_rows = []

    def record(step, df_curr, note=""):
        tr_cnt = int((df_curr["Country"] == "Turkey").sum()) if "Country" in df_curr.columns else 0
        log_rows.append({
            "Adim": step,
            "Kalan_Satir": len(df_curr),
            "Turkiye_Satir": tr_cnt,
            "Aciklama": note,
        })
        print(f"[{step}] Satir: {len(df_curr):,} | Turkiye: {tr_cnt} | {note}")

    df = pd.read_csv(RAW_2025, low_memory=False)
    record("1. Ham Veri (2025)", df, "Stack Overflow 2025 ham anket")

    # 1. Maaş sütunu sayısala çevirme ve eksiklerin elenmesi
    df["ConvertedCompYearly"] = pd.to_numeric(df["ConvertedCompYearly"], errors="coerce")
    df = df[df["ConvertedCompYearly"].notna() & (df["ConvertedCompYearly"] > 0)].copy()
    record("2. Maaş Bilgisi Dolu", df, "ConvertedCompYearly > 0")

    # 2. Aktif çalışan / serbest çalışan filtresi
    valid_emp = {"Employed", "Independent contractor, freelancer, or self-employed"}
    df = df[df["Employment"].isin(valid_emp)].copy()
    record("3. Aktif Çalışan Filtresi", df, "Employed veya Freelance/Self-employed")

    # 3. Ülke bilgisi dolu olanlar
    df = df[df["Country"].notna()].copy()
    record("4. Ülke Bilgisi Dolu", df, "Country != NaN")

    # 4. Makul alt/üst sınır ($3,000 - $550,000) ve bölge içi log-maaş IQR uç değer temizliği
    df = df[(df["ConvertedCompYearly"] >= 3000) & (df["ConvertedCompYearly"] <= 550000)].copy()
    record("5. Makul Maaş Sınırı ($3k-$550k)", df, "Aşırı düşük/yüksek hatalı girişlerin elenmesi")

    df["Region_Group"] = df["Country"].apply(assign_region)
    log_sal = np.log10(df["ConvertedCompYearly"])
    q1 = log_sal.groupby(df["Region_Group"]).transform(lambda s: s.quantile(0.25))
    q3 = log_sal.groupby(df["Region_Group"]).transform(lambda s: s.quantile(0.75))
    iqr = q3 - q1
    df = df[(log_sal >= q1 - 1.5 * iqr) & (log_sal <= q3 + 1.5 * iqr)].copy()
    record("6. Bölge İçi Log-Maaş IQR Temizliği", df, "Her bölge için ayrı log10(USD) IQR uç değer temizliği")

    # 5. Dünya Bankası SGP ve GSYİH zenginleştirmesi
    wb = pd.read_csv(WB_PATH)
    wb = wb.rename(columns={
        "Country": "WB_Country",
        "PA.NUS.PPP": "WB_PPP",
        "NY.GDP.PCAP.CD": "WB_GDP_PCAP_USD",
        "NY.GDP.PCAP.PP.CD": "WB_GDP_PCAP_PPP",
    })
    df["WB_Country"] = df["Country"].map(lambda c: SO_TO_WB.get(c, c))
    df = df.merge(wb[["economy", "WB_Country", "WB_PPP", "WB_GDP_PCAP_USD", "WB_GDP_PCAP_PPP"]], on="WB_Country", how="left")

    # SGP Çarpanı = Kişi başı GSYİH (SGP) / Kişi başı GSYİH (Nominal)
    df["SGP_Carpani"] = np.where(
        (df["WB_GDP_PCAP_USD"] > 0) & (df["WB_GDP_PCAP_PPP"] > 0),
        df["WB_GDP_PCAP_PPP"] / df["WB_GDP_PCAP_USD"],
        1.0
    )
    df["Maas_SGP"] = df["ConvertedCompYearly"] * df["SGP_Carpani"]
    df["Log_Maas_USD"] = np.log1p(df["ConvertedCompYearly"])
    df["Log_Maas_SGP"] = np.log1p(df["Maas_SGP"])

    # Maaş bandı (3 sınıf: Düşük / Orta / Yüksek) - yüzdelik dilimlere göre
    q33, q66 = df["ConvertedCompYearly"].quantile([0.333, 0.667])
    df["Maas_Bandi"] = pd.cut(
        df["ConvertedCompYearly"],
        bins=[-np.inf, q33, q66, np.inf],
        labels=["Düşük", "Orta", "Yüksek"]
    ).astype(str)

    # Deneyim ve kategorik düzenlemeler
    df["WorkExp_Clean"] = pd.to_numeric(df["WorkExp"], errors="coerce")
    df["YearsCode_Clean"] = df["YearsCode"].apply(parse_years)
    df["Exp_Years"] = df["WorkExp_Clean"].fillna(df["YearsCode_Clean"]).clip(0, 50)
    df["Exp_Years"] = df["Exp_Years"].fillna(df["Exp_Years"].median())

    df["Remote_Group"] = df["RemoteWork"].apply(simplify_remote)
    df["Region_Group"] = df["Country"].apply(assign_region)
    df["Is_Similar_Income"] = df["Country"].isin(SIMILAR_INCOME_PEERS).astype(np.int8)

    # Yapay zeka kullanımı ikili değişkenleri
    ai_str = df["AISelect"].fillna("").astype(str)
    df["AI_User"] = ai_str.str.startswith("Yes").astype(np.int8)
    df["AI_Daily"] = (ai_str == "Yes, I use AI tools daily").astype(np.int8)

    # Çoklu seçimli sütunları (0/1) ikili değişkenlere dönüştürme
    lang_df, top_langs = encode_multiselect(df, "LanguageHaveWorkedWith", "lang", top_n=18)
    db_df, top_dbs = encode_multiselect(df, "DatabaseHaveWorkedWith", "db", top_n=12)
    plat_df, top_plats = encode_multiselect(df, "PlatformHaveWorkedWith", "plat", top_n=12)
    web_df, top_webs = encode_multiselect(df, "WebframeHaveWorkedWith", "web", top_n=12)

    base_cols = [
        "ResponseId", "Country", "WB_Country", "economy", "Region_Group", "Is_Similar_Income",
        "DevType", "EdLevel", "OrgSize", "Employment", "RemoteWork", "Remote_Group",
        "Age", "WorkExp_Clean", "YearsCode_Clean", "Exp_Years",
        "ConvertedCompYearly", "Maas_SGP", "SGP_Carpani", "Log_Maas_USD", "Log_Maas_SGP", "Maas_Bandi",
        "WB_PPP", "WB_GDP_PCAP_USD", "WB_GDP_PCAP_PPP",
        "AISelect", "AI_User", "AI_Daily", "JobSat",
        "LanguageHaveWorkedWith", "DatabaseHaveWorkedWith", "PlatformHaveWorkedWith", "WebframeHaveWorkedWith"
    ]
    out_df = pd.concat([df[base_cols], lang_df, db_df, plat_df, web_df], axis=1)

    record("7. Zenginleştirilmiş Final Veri", out_df, f"Toplam {out_df.shape[1]} sütun (54 beceri 0/1 göstergesi dahil)")

    out_df.to_parquet(CLEAN_PARQUET, index=False)
    pd.DataFrame(log_rows).to_csv(CLEAN_LOG, index=False)
    print(f"\nTemiz veri kaydedildi: {CLEAN_PARQUET}")
    print(f"Maaş bandı eşikleri: Düşük <= ${q33:,.0f} | Orta <= ${q66:,.0f} | Yüksek > ${q66:,.0f}")
    print("Top diller:", top_langs[:10])
    print("Top platformlar:", top_plats[:8])


if __name__ == "__main__":
    main()
