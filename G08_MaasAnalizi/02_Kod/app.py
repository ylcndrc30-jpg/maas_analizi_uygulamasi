"""
G08 Yazılım Sektörü Maaş Analizi - Streamlit Karar Destek Arayüzü
Üyeler: Arda Satıcı (24430040003) & Yalçın Dirican (24430040029)
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="G08 | Yazılım Sektörü Maaş Analizi",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VERI_DIR = os.path.join(BASE_DIR, "01_Veri")
MODEL_PATH = os.path.join(BASE_DIR, "03_Model", "model.joblib")
DATA_PATH = os.path.join(VERI_DIR, "so_2025_cleaned.parquet")
METRICS_PATH = os.path.join(VERI_DIR, "model_metrics.json")
EDA_PATH = os.path.join(VERI_DIR, "eda_summary.json")


@st.cache_resource
def load_artifacts():
    artifact = joblib.load(MODEL_PATH)
    df = pd.read_parquet(DATA_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(EDA_PATH, "r", encoding="utf-8") as f:
        eda = json.load(f)
    return artifact, df, metrics, eda


def format_skill_label(col_name: str) -> str:
    prefix_map = {
        "lang_": "Dil",
        "db_": "Veritabanı",
        "plat_": "Platform/Bulut",
        "web_": "Web Framework",
    }
    for p, tag in prefix_map.items():
        if col_name.startswith(p):
            name = col_name[len(p):].replace("_", " ")
            return f"[{tag}] {name}"
    return col_name


def build_feature_row(
    artifact,
    country: str,
    role: str,
    remote: str,
    exp_years: float,
    ed_level: str,
    org_size: str,
    ai_user: int,
    ai_daily: int,
    selected_skills: list,
) -> pd.DataFrame:
    c_ref = artifact["country_ref"]
    row_ref = c_ref[c_ref["Country"] == country]
    if len(row_ref) > 0:
        gdp_pcap = float(row_ref["WB_GDP_PCAP_USD"].iloc[0])
        sgp_mult = float(row_ref["SGP_Carpani"].iloc[0])
    else:
        gdp_pcap = float(c_ref["WB_GDP_PCAP_USD"].median())
        sgp_mult = 1.0

    c_model = country if country in artifact["major_countries"] else "Other"
    r_model = role if role in artifact["major_roles"] else "Other"

    data = {
        "Country_Model": c_model,
        "DevType_Model": r_model,
        "Remote_Group": remote,
        "EdLevel_Model": ed_level,
        "OrgSize_Model": org_size,
        "Exp_Years": float(exp_years),
        "WB_GDP_PCAP_USD": gdp_pcap,
        "SGP_Carpani": sgp_mult,
        "AI_User": int(ai_user),
        "AI_Daily": int(ai_daily),
    }
    for sc in artifact["skill_cols"]:
        data[sc] = 1 if sc in selected_skills else 0
    return pd.DataFrame([data])[artifact["feature_cols"]]


def main():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(DATA_PATH):
        st.error("Model veya temizlenmiş veri bulunamadı. Lütfen önce `01_veri_temizleme.py` ve `03_modelleme.py` scriptlerini çalıştırın.")
        st.stop()

    artifact, df, metrics, eda = load_artifacts()
    skill_label_map = {sc: format_skill_label(sc) for sc in artifact["skill_cols"]}
    label_to_skill = {v: k for k, v in skill_label_map.items()}

    st.title("💼 Yazılım Sektörü Maaş Analizi & İK Ücret Bandı Karar Sistemi")
    st.caption("P8 / G08 · Stack Overflow 2025 + Dünya Bankası SGP/GSYİH Zenginleştirmeli · Arda Satıcı & Yalçın Dirican")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Maaş Panosu",
        "🌍 Ülke Kıyaslama & Tahmin",
        "🚀 Beceri Simülasyonu (İmza Özellik)",
        "🏢 İK Önerisi, Modeller & Etik",
    ])

    # =========================================================================
    # TAB 1: MAAŞ PANOSU
    # =========================================================================
    with tab1:
        st.subheader("Ülke ve Rol Seçimli Küresel Maaş Panosu")
        c1, c2, c3, c4 = st.columns(4)
        top_countries = ["Tümü", "Turkey"] + [c for c in df["Country"].value_counts().head(20).index if c != "Turkey"]
        sel_country = c1.selectbox("Ülke Filtresi", top_countries, index=1)
        roles_list = ["Tümü"] + df["DevType"].value_counts().head(15).index.tolist()
        sel_role = c2.selectbox("Rol Filtresi", roles_list, index=0)
        sel_remote = c3.selectbox("Çalışma Düzeni", ["Tümü", "Remote", "Hybrid", "In-person"], index=0)
        metric_mode = c4.radio("Maaş Ölçütü", ["Nominal USD", "SGP (Uluslararası $)"], horizontal=True)

        dff = df.copy()
        if sel_country != "Tümü":
            dff = dff[dff["Country"] == sel_country]
        if sel_role != "Tümü":
            dff = dff[dff["DevType"] == sel_role]
        if sel_remote != "Tümü":
            dff = dff[dff["Remote_Group"] == sel_remote]

        y_col = "ConvertedCompYearly" if metric_mode == "Nominal USD" else "Maas_SGP"
        unit_sym = "$" if metric_mode == "Nominal USD" else "Int$"

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Gözlem Sayısı (N)", f"{len(dff):,}")
        if len(dff) > 0:
            k2.metric("Medyan Yıllık Maaş", f"{dff[y_col].median():,.0f} {unit_sym}")
            k3.metric("Q25 – Q75 Bandı", f"{dff[y_col].quantile(0.25):,.0f} – {dff[y_col].quantile(0.75):,.0f}")
            k4.metric("Medyan Deneyim", f"{dff['Exp_Years'].median():.1f} yıl")
        else:
            st.warning("Seçilen filtre kombinasyonu için kayıt bulunamadı.")

        col_l, col_r = st.columns(2)
        with col_l:
            reg_df = pd.DataFrame(eda["region_stats"])
            fig_reg = px.bar(
                reg_df.melt(id_vars="Region_Group", value_vars=["Medyan_USD", "Medyan_SGP"], var_name="Ölçüt", value_name="Maaş"),
                x="Region_Group", y="Maaş", color="Ölçüt", barmode="group",
                title="Bölgelere Göre Medyan Maaş: Nominal USD vs SGP",
                template="plotly_white",
            )
            st.plotly_chart(fig_reg, use_container_width=True)

        with col_r:
            if len(dff) >= 5:
                fig_hist = px.histogram(
                    dff, x=y_col, nbins=30, color="Remote_Group",
                    title=f"Seçili Filtre Maaş Dağılımı ({sel_country})",
                    labels={y_col: f"Yıllık Maaş ({unit_sym})"},
                    template="plotly_white",
                )
                st.plotly_chart(fig_hist, use_container_width=True)

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            tr_rem = pd.DataFrame(eda["tr_remote_stats"])
            tr_rem = tr_rem[tr_rem["Remote_Group"] != "Bilinmiyor"]
            fig_tr_rem = px.bar(
                tr_rem, x="Remote_Group", y="Medyan_USD", color="Remote_Group", text_auto=",.0f",
                title="Türkiye'de Uzaktan Çalışma Primi (Medyan USD)",
                template="plotly_white",
            )
            st.plotly_chart(fig_tr_rem, use_container_width=True)

        with col_b2:
            ai_df = pd.DataFrame(eda["ai_global"])
            fig_ai = px.bar(
                ai_df, x="AISelect", y="Medyan_USD", color="Medyan_Exp",
                title="YZ Araçları Kullanım Sıklığı ve Medyan Maaş (Küresel)",
                labels={"AISelect": "YZ Kullanımı", "Medyan_USD": "Medyan USD", "Medyan_Exp": "Medyan Deneyim"},
                template="plotly_white",
            )
            st.plotly_chart(fig_ai, use_container_width=True)

    # =========================================================================
    # TAB 2: ÜLKE KIYASLAMA & MAAŞ TAHMİN ARACI
    # =========================================================================
    with tab2:
        st.subheader("Ülke Kıyaslama & Kişiselleştirilmiş Maaş Tahmin Aracı")
        st.markdown("Ülke, deneyim, rol, çalışma şekli ve becerilerinizi girerek **tahmini maaş aralığı** ve **maaş bandı** sınıfınızı görün.")

        left, right = st.columns([1, 1.3])
        with left:
            p_country = st.selectbox("Ülke", ["Turkey", "Germany", "United Kingdom of Great Britain and Northern Ireland", "Netherlands", "Poland", "Spain", "United States of America", "Brazil"], index=0)
            p_role = st.selectbox("Rol", artifact["major_roles"], index=artifact["major_roles"].index("Developer, full-stack") if "Developer, full-stack" in artifact["major_roles"] else 0)
            p_exp = st.slider("Profesyonel Deneyim (Yıl)", 0, 35, 7)
            p_remote = st.selectbox("Çalışma Şekli", ["Remote", "Hybrid", "In-person"], index=0)
            p_ed = st.selectbox("Eğitim Düzeyi", artifact["ed_levels"], index=0)
            p_org = st.selectbox("Şirket Büyüklüğü", artifact["org_sizes"], index=0)
            p_ai = st.checkbox("Yapay Zeka Araçlarını Aktif Kullanıyor", value=True)
            p_ai_daily = st.checkbox("Günlük YZ Kullanımı", value=True) if p_ai else False

            default_skills = [s for s in ["lang_Python", "lang_JavaScript", "lang_SQL", "plat_Docker", "db_PostgreSQL"] if s in artifact["skill_cols"]]
            p_skill_labels = st.multiselect(
                "Bildiğiniz Teknolojiler / Beceriler",
                options=list(skill_label_map.values()),
                default=[skill_label_map[s] for s in default_skills],
            )
            p_skills = [label_to_skill[lbl] for lbl in p_skill_labels]

        with right:
            X_in = build_feature_row(
                artifact, p_country, p_role, p_remote, p_exp, p_ed, p_org,
                int(p_ai), int(p_ai_daily), p_skills
            )
            pred_log = float(artifact["reg_model"].predict(X_in)[0])
            pred_usd = float(np.expm1(pred_log))
            sgp_mult = float(X_in["SGP_Carpani"].iloc[0])
            pred_sgp = pred_usd * sgp_mult

            # Tahmini aralık (± %20 belirsizlik bandı)
            low_est, high_est = pred_usd * 0.80, pred_usd * 1.25
            band_pred = artifact["clf_model"].predict(X_in)[0]
            band_probs = artifact["clf_model"].predict_proba(X_in)[0]
            classes = list(artifact["clf_model"].classes_)

            m1, m2, m3 = st.columns(3)
            m1.metric("Tahmini Yıllık Maaş", f"${pred_usd:,.0f}")
            m2.metric("Tahmini Aralık", f"${low_est:,.0f} – ${high_est:,.0f}")
            m3.metric("SGP Karşılığı", f"{pred_sgp:,.0f} Int$")

            st.info(f"**Sınıflandırma Tahmini (Küresel Maaş Bandı):** `{band_pred}`  |  " +
                    " · ".join([f"{c}: %{p*100:.1f}" for c, p in zip(classes, band_probs)]))

            # Aynı profille ülke kıyaslaması
            comp_countries = [
                ("Turkey", "Türkiye"),
                ("Poland", "Polonya"),
                ("Spain", "İspanya"),
                ("Germany", "Almanya"),
                ("United Kingdom of Great Britain and Northern Ireland", "İngiltere"),
                ("Netherlands", "Hollanda"),
                ("United States of America", "ABD"),
            ]
            comp_rows = []
            for raw_c, tr_c in comp_countries:
                xc = build_feature_row(artifact, raw_c, p_role, p_remote, p_exp, p_ed, p_org, int(p_ai), int(p_ai_daily), p_skills)
                u_val = float(np.expm1(artifact["reg_model"].predict(xc)[0]))
                s_val = u_val * float(xc["SGP_Carpani"].iloc[0])
                comp_rows.append({"Ülke": tr_c, "Tahmini Nominal USD": u_val, "Tahmini SGP (Int$)": s_val})
            comp_df = pd.DataFrame(comp_rows)

            fig_comp = px.bar(
                comp_df.melt(id_vars="Ülke", var_name="Ölçüt", value_name="Maaş"),
                x="Ülke", y="Maaş", color="Ölçüt", barmode="group",
                title="Aynı Profil İçin Ülkelere Göre Tahmini Maaş Kıyaslaması",
                template="plotly_white",
            )
            st.plotly_chart(fig_comp, use_container_width=True)

    # =========================================================================
    # TAB 3: İMZA ÖZELLİK — BECERİ SİMÜLASYONU
    # =========================================================================
    with tab3:
        st.subheader("🚀 İmza Özellik: \"Şu Beceriyi Eklersem Maaşım Ne Kadar Değişir?\"")
        st.markdown("Mevcut profilinize yeni bir dil, veritabanı veya bulut teknolojisi eklediğinizde **model tahmini** ve **Ridge ceteris-paribus marjinal etkisini** görün.")

        s1, s2 = st.columns([1, 1.4])
        with s1:
            sim_country = st.selectbox("Simülasyon Ülkesi", ["Turkey", "Germany", "United Kingdom of Great Britain and Northern Ireland", "United States of America"], index=0, key="sim_c")
            sim_role = st.selectbox("Simülasyon Rolü", artifact["major_roles"], index=artifact["major_roles"].index("Developer, back-end") if "Developer, back-end" in artifact["major_roles"] else 0, key="sim_r")
            sim_exp = st.slider("Deneyim (Yıl)", 0, 30, 6, key="sim_exp")
            sim_remote = st.selectbox("Çalışma Düzeni", ["Remote", "Hybrid", "In-person"], index=0, key="sim_rem")

            base_defaults = [s for s in ["lang_JavaScript", "lang_SQL", "db_MySQL"] if s in artifact["skill_cols"]]
            curr_labels = st.multiselect(
                "Mevcut Becerileriniz",
                options=list(skill_label_map.values()),
                default=[skill_label_map[s] for s in base_defaults],
                key="sim_curr",
            )
            curr_skills = [label_to_skill[l] for l in curr_labels]

            avail_add = [lbl for sk, lbl in skill_label_map.items() if sk not in curr_skills]
            add_defaults = [skill_label_map[s] for s in ["plat_Kubernetes", "plat_Amazon_Web_Services_AWS", "lang_Go"] if s in artifact["skill_cols"] and s not in curr_skills]
            add_labels = st.multiselect(
                "Eklemek İstediğiniz Yeni Beceriler",
                options=avail_add,
                default=add_defaults[:2],
                key="sim_add",
            )
            add_skills = [label_to_skill[l] for l in add_labels]

        with s2:
            x_base = build_feature_row(artifact, sim_country, sim_role, sim_remote, sim_exp, artifact["ed_levels"][0], artifact["org_sizes"][0], 1, 1, curr_skills)
            x_new = build_feature_row(artifact, sim_country, sim_role, sim_remote, sim_exp, artifact["ed_levels"][0], artifact["org_sizes"][0], 1, 1, curr_skills + add_skills)

            base_usd = float(np.expm1(artifact["reg_model"].predict(x_base)[0]))
            new_usd = float(np.expm1(artifact["reg_model"].predict(x_new)[0]))
            diff_usd = new_usd - base_usd
            diff_pct = (diff_usd / base_usd) * 100 if base_usd > 0 else 0.0

            # Ridge ceteris-paribus marjinal artış
            ridge_base = float(np.expm1(artifact["ridge_model"].predict(x_base)[0]))
            ridge_new = float(np.expm1(artifact["ridge_model"].predict(x_new)[0]))
            ridge_pct = ((ridge_new - ridge_base) / ridge_base) * 100 if ridge_base > 0 else 0.0

            k_a, k_b, k_c = st.columns(3)
            k_a.metric("Mevcut Tahmini Maaş", f"${base_usd:,.0f}")
            k_b.metric("Yeni Becerilerle Tahmin", f"${new_usd:,.0f}", delta=f"{diff_usd:+,.0f} $ ({diff_pct:+.1f}%)")
            k_c.metric("Ridge Ceteris-Paribus Etki", f"{ridge_pct:+.1f}%")

            # En çok maaş artıran ilk 15 beceri (Ridge kontrollü)
            se_df = artifact["skill_effects"].head(15).copy()
            se_df["Beceri"] = se_df["Skill_Col"].map(format_skill_label)
            fig_sk = px.bar(
                se_df.sort_values("Pct_Salary_Effect"),
                x="Pct_Salary_Effect", y="Beceri", orientation="h",
                color="Pct_Salary_Effect", color_continuous_scale="Tealgrn",
                title="Diğer Tüm Değişkenler Sabitken Maaşı En Çok Artıran 15 Beceri (%)",
                labels={"Pct_Salary_Effect": "Marjinal Maaş Artışı (%)", "Beceri": ""},
                template="plotly_white",
            )
            st.plotly_chart(fig_sk, use_container_width=True)

        st.divider()
        shap_df = artifact["shap_top"].head(15).copy()
        fig_shap = px.bar(
            shap_df.sort_values("Mean_Abs_SHAP"),
            x="Mean_Abs_SHAP", y="Feature", orientation="h",
            title=f"SHAP Özellik Önemi ({artifact['best_reg_name']} - Ortalama |SHAP| Etkisi)",
            labels={"Mean_Abs_SHAP": "Ortalama |SHAP| (log maaş etkisi)", "Feature": "Özellik"},
            template="plotly_white",
        )
        st.plotly_chart(fig_shap, use_container_width=True)

    # =========================================================================
    # TAB 4: İK ÖNERİSİ, MODELLER & ETİK
    # =========================================================================
    with tab4:
        st.subheader("🏢 İzmir Yazılım Şirketi İK Direktörüne Sayısal Ücret Bandı Önerisi")
        sr = eda["senior_summary"]
        c_hr1, c_hr2, c_hr3, c_hr4 = st.columns(4)
        c_hr1.metric("TR Kıdemli (5+ Yıl) Medyan", f"${sr['TR_Senior_Median_USD']:,.0f}")
        c_hr2.metric("TR Yerinde/Hibrit Kıdemli", f"${sr['TR_Senior_OnsiteHybrid_Median_USD']:,.0f}")
        c_hr3.metric("TR Uzaktan (Remote) Kıdemli", f"${sr['TR_Senior_Remote_Median_USD']:,.0f}", delta="+%40.8 Prim")
        c_hr4.metric("Önerilen Rekabetçi Bant", f"${sr['TR_Senior_Remote_Median_USD']:,.0f} – ${sr['TR_Senior_Q75_USD']:,.0f}")

        st.markdown(f"""
        **Yönetici Özeti:**
        - Türkiye'de yerinde/hibrit çalışan kıdemli geliştiricilerin medyan yıllık maaşı **${sr['TR_Senior_OnsiteHybrid_Median_USD']:,.0f}** iken, Türkiye'den **uzaktan (remote)** çalışan kıdemlilerin medyanı **${sr['TR_Senior_Remote_Median_USD']:,.0f}** seviyesindedir (**+%40.8** uzaktan çalışma primi).
        - Doğu/Güney Avrupa kıdemli medyanı **${sr['EU_East_Senior_Median_USD']:,.0f}**, Batı/Kuzey Avrupa kıdemli medyanı **${sr['EU_West_Senior_Median_USD']:,.0f}** düzeyindedir.
        - **SGP (Satın Alma Gücü Paritesi)** ile bakıldığında Türkiye'deki kıdemli medyanı (**{sr['TR_Senior_Median_SGP']:,.0f} Int$**), Batı Avrupa kıdemli medyanı (**{sr['EU_West_Senior_Median_SGP']:,.0f} Int$**) ile yarışmaktadır.
        - **İK Aksiyon Önerisi:** İzmir'deki 200 kişilik şirketin kıdemli geliştirici kaybını durdurabilmesi için ücret bandını **yıllık $50,500 – $72,000 USD** (Q50 Remote – Q75 Türkiye kıdemli aralığı) seviyesine çekmesi ve esnek/uzaktan çalışma imkânı sunması önerilir.
        """)

        st.divider()
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.markdown("#### Regresyon Model Karşılaştırması (`Log_Maas_USD`)")
            st.dataframe(pd.DataFrame(metrics["reg_results"]), use_container_width=True, hide_index=True)
        with m_col2:
            st.markdown("#### Sınıflandırma Model Karşılaştırması (`Düşük / Orta / Yüksek`)")
            clf_table = [{k: v for k, v in r.items() if k != "Confusion_Matrix"} for r in metrics["clf_results"]]
            st.dataframe(pd.DataFrame(clf_table), use_container_width=True, hide_index=True)

        st.divider()
        st.markdown("""
        #### ⚖️ Etik, Yanlılık ve Sınırlılıklar
        - **Gönüllülük ve Beyan Yanlılığı:** Stack Overflow anketi gönüllülük esasına dayanır; yüksek gelirli veya İngilizce bilen geliştiriciler ankete daha fazla katılma eğilimindedir (temsil sorunu).
        - **Döviz Kuru ve Enflasyon Etkisi:** Türkiye gibi yüksek enflasyonlu ekonomilerde anlık kur dalgalanmaları nominal USD dönüşümlerini etkileyebilir; bu nedenle SGP düzeltmesi kritik önem taşır.
        - **Hassas Değişkenler:** Yaş, eğitim düzeyi veya ülke gibi değişkenler ücret kararlarında ayrımcılık aracı olarak değil, yalnızca makroekonomik piyasa kıyaslaması amacıyla kullanılmalıdır.
        """)


if __name__ == "__main__":
    main()
