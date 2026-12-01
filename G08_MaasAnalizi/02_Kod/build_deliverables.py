"""
build_deliverables.py
Gerçek analiz çıktılarından (cleaning_log.csv, eda_summary.json, model_metrics.json)
G08_FinalRapor.html ve G08_Sunum.html dosyalarını üretir.
"""

import os
import json
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VERI_DIR = os.path.join(BASE_DIR, "01_Veri")
RAPOR_DIR = os.path.join(BASE_DIR, "04_Rapor")
SUNUM_DIR = os.path.join(BASE_DIR, "05_Sunum")

with open(os.path.join(VERI_DIR, "eda_summary.json"), "r", encoding="utf-8") as f:
    eda = json.load(f)
with open(os.path.join(VERI_DIR, "model_metrics.json"), "r", encoding="utf-8") as f:
    metrics = json.load(f)
clean_log = pd.read_csv(os.path.join(VERI_DIR, "cleaning_log.csv"))

sr = eda["senior_summary"]


def df_to_html_table(rows, cols=None):
    df = pd.DataFrame(rows)
    if cols:
        df = df[cols]
    return df.to_html(index=False, border=0, classes="data-table")


def build_report():
    clean_tbl = clean_log.to_html(index=False, border=0, classes="data-table")
    reg_tbl = df_to_html_table(metrics["reg_results"])
    clf_tbl = df_to_html_table(
        [{k: v for k, v in r.items() if k != "Confusion_Matrix"} for r in metrics["clf_results"]]
    )
    skill_tbl = df_to_html_table(metrics["top_skill_effects"][:10])
    shap_tbl = df_to_html_table(metrics["top_shap_features"][:10])
    reg_stats_tbl = df_to_html_table(
        eda["region_stats"],
        cols=["Region_Group", "Kisi_Sayisi", "Medyan_USD", "Medyan_SGP", "Q25_USD", "Q75_USD"],
    )

    html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>G08 Final Rapor - Yazılım Sektörü Maaş Analizi</title>
<style>
  @page {{ size: A4; margin: 20mm 18mm; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #1f2937; line-height: 1.55; font-size: 11pt; }}
  .cover {{ border-bottom: 4px solid #b45309; padding-bottom: 14px; margin-bottom: 22px; }}
  .tag {{ color: #b45309; font-weight: 700; font-size: 10pt; letter-spacing: 0.06em; text-transform: uppercase; }}
  h1 {{ font-size: 22pt; margin: 6px 0; color: #111827; }}
  h2 {{ font-size: 14pt; color: #92400e; border-bottom: 1px solid #e5e7eb; padding-bottom: 4px; margin-top: 22px; }}
  h3 {{ font-size: 11.5pt; color: #1f2937; margin-top: 14px; }}
  .meta {{ color: #4b5563; font-size: 10pt; }}
  .callout {{ background: #fef3c7; border-left: 4px solid #d97706; padding: 12px 16px; margin: 14px 0; border-radius: 4px; }}
  .abstract {{ background: #f3f4f6; border-left: 4px solid #374151; padding: 12px 16px; margin: 14px 0; border-radius: 4px; }}
  .data-table {{ width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 9.5pt; }}
  .data-table th {{ background: #1e293b; color: #fff; text-align: left; padding: 7px 8px; }}
  .data-table td {{ border-bottom: 1px solid #e5e7eb; padding: 6px 8px; }}
  .data-table tr:nth-child(even) td {{ background: #f9fafb; }}
  .kpi-grid {{ display: flex; gap: 12px; margin: 12px 0; }}
  .kpi {{ flex: 1; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 10px 12px; }}
  .kpi .lbl {{ font-size: 8.5pt; color: #64748b; text-transform: uppercase; }}
  .kpi .val {{ font-size: 14pt; font-weight: 700; color: #0f172a; margin-top: 4px; }}
</style>
</head>
<body>
  <div class="cover">
    <div class="tag">Mersin Üniversitesi · Yönetim Bilişim Sistemleri · 2026–2027 Güz · P8 / G08</div>
    <h1>Yazılım Sektörü Maaş Analizi ve Rekabetçi Ücret Bandı Önerisi</h1>
    <div class="meta"><strong>Hazırlayanlar:</strong> Arda Satıcı (24430040003) &amp; Yalçın Dirican (24430040029) &nbsp;|&nbsp; <strong>Tarih:</strong> Aralık 2026</div>
  </div>

  <div class="abstract">
    <strong>English Abstract:</strong> This study addresses talent retention for a 200-employee software company in İzmir facing developer attrition to international remote roles. Using the 2025 Stack Overflow Developer Survey (49,191 raw responses; 20,747 cleaned records) enriched with World Bank Purchasing Power Parity (<code>PA.NUS.PPP</code>) and GDP per capita indicators via <code>wbgapi</code>, we compare Turkey against European and upper-middle-income peers. While Turkey's senior (5+ years) median nominal salary is $45,446, PPP adjustment reveals 110,658 Int$ purchasing power—comparable to Western Europe (106,157 Int$). However, remote seniors in Turkey earn $50,496 versus $35,852 for onsite/hybrid peers (+40.8% remote premium). We train regression models on <code>log(salary)</code> (Gradient Boosting achieves R² = 0.6816) and salary-band classifiers (Logistic Regression achieves 70.34% accuracy), explain drivers via SHAP, and recommend a competitive senior compensation band of <strong>$50,500–$72,000</strong> annually alongside flexible remote policies.
  </div>

  <h2>1. Yönetici Özeti ve İK Direktörüne Sayısal Ücret Bandı Önerisi</h2>
  <p>İzmir'deki 200 kişilik yazılım şirketimizin kıdemli (5+ yıl deneyimli) geliştiricileri yurt dışına uzaktan çalışmaya kaybetmesini önlemek amacıyla küresel anket ve makroekonomik veriler analiz edilmiştir.</p>

  <div class="kpi-grid">
    <div class="kpi"><div class="lbl">TR Kıdemli (Yerinde/Hibrit)</div><div class="val">${sr['TR_Senior_OnsiteHybrid_Median_USD']:,.0f}</div></div>
    <div class="kpi"><div class="lbl">TR Kıdemli (Uzaktan)</div><div class="val">${sr['TR_Senior_Remote_Median_USD']:,.0f}</div></div>
    <div class="kpi"><div class="lbl">TR Kıdemli Q75 Eşiği</div><div class="val">${sr['TR_Senior_Q75_USD']:,.0f}</div></div>
    <div class="kpi"><div class="lbl">Doğu/Güney Avrupa Kıdemli</div><div class="val">${sr['EU_East_Senior_Median_USD']:,.0f}</div></div>
  </div>

  <div class="callout">
    <strong>İK Direktörüne Net Öneri:</strong> Kıdemli geliştiricileri elde tutmak için yıllık ücret bandı <strong>$50,500 – $72,000 USD</strong> (Türkiye Remote medyanı ile Q75 aralığı; aylık ~$4,200 – $6,000 brüt eşdeğeri) seviyesine konumlandırılmalıdır. Sadece yerel ofis/hibrit medyanında ($35,852) kalmak, %40.8'lik uzaktan çalışma primi nedeniyle yetenek kaybını hızlandırmaktadır. SGP bazında bu bant, geliştiriciye Batı Avrupa ($87,011 nominal / 106,157 Int$ SGP) ile rekabet edebilecek yaşam standardı sunar.
  </div>

  <h2>2. Veri Edinme, Temizleme ve SGP Zenginleştirmesi</h2>
  <p>Stack Overflow 2025 Developer Survey (49,191 satır, 172 sütun) resmi arşivden indirilmiş; Dünya Bankası <code>PA.NUS.PPP</code>, <code>NY.GDP.PCAP.CD</code> ve <code>NY.GDP.PCAP.PP.CD</code> göstergeleriyle birleştirilmiştir. Nominal USD maaşları, ülke fiyat düzeyi oranı (<code>NY.GDP.PCAP.PP.CD / NY.GDP.PCAP.CD</code>; Türkiye için ~2.435) ile çarpılarak Uluslararası Dolar (<code>Maas_SGP</code>) cinsine dönüştürülmüştür. Çoklu seçimli dil, veritabanı, bulut/platform ve web framework sütunları 54 adet ikili (0/1) değişkene ayrıştırılmıştır.</p>
  {clean_tbl}

  <h2>3. Keşifsel Veri Analizi: Türkiye, Avrupa ve Benzer Gelirli Ülkeler</h2>
  <p>Türkiye (medyan $37,872 nominal; 92,216 Int$ SGP), nominal USD açısından benzer gelirli ülkeler olan Brezilya ($32,767) ve Meksika ($35,924) ile aynı kümede yer alırken, SGP bazında daha yüksek alım gücü sunmaktadır.</p>
  {reg_stats_tbl}

  <h2>4. Özgün Araştırma Soruları</h2>
  <h3>4.1. Türkiye'de Uzaktan Çalışma Primi Ne Kadar?</h3>
  <p>Tüm Türkiye örnekleminde (N=149) yerinde (<code>In-person</code>) çalışanların medyan maaşı <strong>$25,248</strong>, hibrit çalışanların <strong>$40,397</strong>, tamamen uzaktan (<code>Remote</code>) çalışanların ise <strong>$42,416</strong>'dır (+%68.0). Kıdemli (5+ yıl) geliştiricilerde ise uzaktan çalışma primi <strong>+%40.8</strong> ($50,496 vs $35,852) olarak ölçülmüştür.</p>

  <h3>4.2. Yapay Zeka Araçlarını Kullananlar Daha Yüksek Maaş Alıyor mu?</h3>
  <p>Küresel ham medyanlarda günlük YZ kullananlar ($80,113; medyan deneyim 11 yıl) hiç kullanmayanlardan ($84,922; medyan deneyim 13 yıl) bir miktar daha düşük görünmektedir. Bunun nedeni genç/az deneyimli geliştiricilerin YZ araçlarını daha hızlı benimsemesidir (<strong>deneyim karıştırıcı etkisi / Simpson Paradoksu</strong>). Çok değişkenli modelde deneyim ve ülke sabit tutulduğunda YZ kullanımının tek başına doğrudan büyük bir maaş sıçraması yaratmadığı, belirleyici faktörlerin ülke GSYİH'si, deneyim ve bulut/altyapı becerileri olduğu görülmektedir.</p>

  <h2>5. Modelleme, Değerlendirme ve SHAP Açıklamaları</h2>
  <p>Hedef değişken <code>Log_Maas_USD</code> için 80/20 tabakalı eğitim/test ayrımı kullanılmıştır. <strong>Gradient Boosting</strong> (R² = 0.6816, MAE = $26,746) en yüksek regresyon başarısını elde etmiştir. Maaş bandı (Düşük ≤ $60k, Orta ≤ $108.9k, Yüksek &gt; $108.9k) sınıflandırmasında ise <strong>Logistic Regression</strong> (%70.34 doğruluk, F1 = 0.7036) en iyi sonucu vermiştir.</p>
  <h3>Regresyon Sonuçları</h3>
  {reg_tbl}
  <h3>Sınıflandırma Sonuçları</h3>
  {clf_tbl}
  <h3>Maaşı En Çok Artıran İlk 10 Beceri (Ridge Kontrollü % Etki)</h3>
  {skill_tbl}
  <h3>SHAP Özellik Önemi (Gradient Boosting TreeExplainer)</h3>
  {shap_tbl}

  <h2>6. Etik, Yanlılık ve Sınırlılıklar</h2>
  <ul>
    <li><strong>Gönüllülük ve Temsil Sorunu:</strong> Anket gönüllülük esasına dayanır; İngilizce bilen ve küresel topluluklara entegre geliştiriciler örneklemde aşırı temsil edilir. Bu durum Türkiye'deki gerçek yerel piyasa ortalamasını yukarı yönlü kaydırabilir.</li>
    <li><strong>Beyan Yanlılığı ve Kur Etkisi:</strong> Ücretler öz-beyana dayanır; yüksek enflasyonlu ülkelerde anlık döviz kuru değişimleri nominal USD karşılaştırmalarını bozabilir (SGP düzeltmesi bu etkiyi azaltır).</li>
    <li><strong>Hassas Değişkenler:</strong> Yaş, eğitim ve ülke gibi değişkenler bireysel ücret ayrımcılığı için değil, yalnızca kurumsal ücret bandı benchmark'ı için kullanılmalıdır.</li>
  </ul>
</body>
</html>"""

    out_html = os.path.join(RAPOR_DIR, "G08_FinalRapor.html")
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    print("Rapor HTML oluşturuldu:", out_html)


def build_slides():
    clean_tbl = clean_log[["Adim", "Kalan_Satir", "Turkiye_Satir", "Aciklama"]].to_html(index=False, border=0)
    reg_tbl = df_to_html_table(metrics["reg_results"])
    clf_tbl = df_to_html_table(
        [{k: v for k, v in r.items() if k != "Confusion_Matrix"} for r in metrics["clf_results"]]
    )
    country_tbl = df_to_html_table(
        sorted(eda["country_stats"], key=lambda x: x["Medyan_USD"], reverse=True),
        cols=["Country_Short", "N", "Medyan_USD", "Medyan_SGP"],
    )
    exp_tr_tbl = df_to_html_table(
        eda["exp_stats_tr"],
        cols=["Exp_Band", "N", "Medyan_USD", "Medyan_SGP"],
    )
    role_tbl = df_to_html_table(
        sorted(eda["role_stats"], key=lambda x: x["Medyan_USD"], reverse=True),
        cols=["DevType", "N", "Medyan_USD", "Medyan_SGP"],
    )
    skill_tbl = df_to_html_table(metrics["top_skill_effects"][:8])
    shap_tbl = df_to_html_table(metrics["top_shap_features"][:8])

    slides_html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>G08 Sunum - Yazılım Sektörü Maaş Analizi</title>
<style>
  @page {{ size: A4 landscape; margin: 10mm; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #1e293b; margin: 0; }}
  .slide {{ page-break-after: always; padding: 18px 24px; border: 1px solid #e2e8f0; border-radius: 8px; height: 175mm; box-sizing: border-box; position: relative; }}
  .slide:last-child {{ page-break-after: auto; }}
  .hdr {{ color: #b45309; font-size: 9.5pt; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; }}
  .ftr {{ position: absolute; bottom: 10px; left: 24px; right: 24px; font-size: 8.5pt; color: #64748b; display: flex; justify-content: space-between; border-top: 1px solid #e2e8f0; padding-top: 4px; }}
  h1 {{ font-size: 24pt; color: #0f172a; margin: 12px 0 6px; }}
  h2 {{ font-size: 16pt; color: #92400e; border-bottom: 2px solid #f59e0b; padding-bottom: 5px; margin: 6px 0 10px; }}
  ul {{ font-size: 11.5pt; line-height: 1.55; margin: 6px 0; }}
  li {{ margin-bottom: 5px; }}
  .box {{ background: #fef3c7; border-left: 5px solid #d97706; padding: 9px 13px; font-size: 10.5pt; margin-top: 8px; border-radius: 4px; }}
  .ne-yaptik {{ background: #eff6ff; border-left: 5px solid #2563eb; padding: 8px 12px; font-size: 10.5pt; margin: 6px 0 8px; border-radius: 4px; color: #1e3a8a; }}
  .grid2 {{ display: flex; gap: 16px; }}
  .col {{ flex: 1; }}
  .kpi-row {{ display: flex; gap: 10px; margin: 10px 0; }}
  .kpi {{ flex: 1; background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 6px; padding: 8px 10px; }}
  .kpi .lbl {{ font-size: 8pt; color: #64748b; text-transform: uppercase; }}
  .kpi .val {{ font-size: 14pt; font-weight: 700; color: #0f172a; margin-top: 3px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 6px; font-size: 9.5pt; }}
  th {{ background: #1e293b; color: #fff; padding: 6px 7px; text-align: left; }}
  td {{ border-bottom: 1px solid #cbd5e1; padding: 5px 7px; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  code {{ background: #f1f5f9; padding: 1px 4px; border-radius: 3px; font-size: 9.5pt; }}
</style>
</head>
<body>

  <!-- SLAYT 1 -->
  <div class="slide">
    <div class="hdr">Mersin Üniversitesi · Yönetim Bilişim Sistemleri · 2026–2027 Güz · P8 / G08</div>
    <h1 style="margin-top:26px;">Yazılım Sektörü Maaş Analizi</h1>
    <p style="font-size:15pt; color:#475569; margin-bottom:18px;">Regresyon, Sınıflandırma, SHAP ve SGP Tabanlı İK Ücret Bandı Karar Sistemi</p>
    <div class="box"><strong>Senaryo:</strong> İzmir'de 200 kişilik bir yazılım şirketinin İK direktörü, yurt dışına uzaktan çalışmaya kaybettiği geliştiricileri tutabilmek için rekabetçi bir ücret bandı oluşturmak istiyor.</div>
    <div class="kpi-row" style="margin-top:22px;">
      <div class="kpi"><div class="lbl">Ham Anket Verisi</div><div class="val">49.191 Katılımcı</div></div>
      <div class="kpi"><div class="lbl">Temiz Analiz Verisi</div><div class="val">20.747 Kayıt (TR: 149)</div></div>
      <div class="kpi"><div class="lbl">En İyi Regresyon (R²)</div><div class="val">0.6816 (GBM)</div></div>
      <div class="kpi"><div class="lbl">Önerilen Kıdemli Bandı</div><div class="val">$50.5k – $72.0k</div></div>
    </div>
    <div class="ftr"><span>Arda Satıcı (24430040003) &amp; Yalçın Dirican (24430040029)</span><span>2 Aralık 2026 · Slayt 1 / 14</span></div>
  </div>

  <!-- SLAYT 2 -->
  <div class="slide">
    <div class="hdr">Bölüm 1 · İş Problemi ve Araştırma Soruları (Arda Satıcı)</div>
    <h2>İK Senaryosu ve Yönetime Cevaplanacak Sorular</h2>
    <div class="ne-yaptik"><strong>Bu Bölümde Ne Yaptık?</strong> Projeye başlarken İzmir'deki yazılım şirketinin yaşadığı kıdemli yazılımcı kaybını sayısal bir İK problemine dönüştürdük. Karar vericinin ihtiyaç duyduğu temel ücret bandı sorusunu ve analizi derinleştirecek iki özgün araştırma sorusunu netleştirdik.</div>
    <ul>
      <li><strong>Şirket Bağlamı:</strong> İzmir merkezli, 200 çalışanlı bir yazılım şirketi; özellikle <strong>5+ yıl deneyimli kıdemli geliştiricilerini</strong> Avrupa ve ABD merkezli uzaktan (remote) iş tekliflerine kaybetmektedir.</li>
      <li><strong>Temel Problem:</strong> Yerel maaş piyasası ile küresel uzaktan çalışma piyasası arasında ciddi bir nominal USD farkı vardır; ancak yaşam maliyeti (Satın Alma Gücü Paritesi - SGP) bu farkı kısmen dengelemektedir.</li>
    </ul>
    <div class="grid2" style="margin-top:10px;">
      <div class="col box">
        <strong>Yönetime Cevaplanacak Ana Soru:</strong><br>
        Şirketin kıdemli geliştiricilere sunduğu ücret, uzaktan çalışma alternatifiyle rekabet edebilmek için <strong>hangi sayısal bantta</strong> olmalı?
      </div>
      <div class="col box">
        <strong>Özgün Araştırma Sorularımız:</strong><br>
        1. Türkiye'de <strong>uzaktan çalışma primi</strong> ne kadar?<br>
        2. <strong>Yapay zeka araçlarını</strong> kullananlar daha yüksek maaş alıyor mu?
      </div>
    </div>
    <div class="ftr"><span>G08 Yazılım Sektörü Maaş Analizi</span><span>Slayt 2 / 14</span></div>
  </div>

  <!-- SLAYT 3 -->
  <div class="slide">
    <div class="hdr">Bölüm 1 · Veri Edinme ve Zenginleştirme (Arda Satıcı)</div>
    <h2>Veri Kaynakları: Stack Overflow 2025 + Dünya Bankası</h2>
    <div class="ne-yaptik"><strong>Bu Bölümde Ne Yaptık?</strong> Küresel yazılımcı maaşlarını çekmek için Stack Overflow 2025 anketini Python <code>requests</code> ile indirdik. Ülkeler arası yaşam maliyeti farkını hesaba katabilmek için Dünya Bankası'ndan <code>wbgapi</code> ile satın alma gücü paritesi (SGP) ve kişi başı GSYİH verilerini çekip ülke adına göre iki tabloyu birleştirdik.</div>
    <div class="grid2">
      <div class="col">
        <ul>
          <li><strong>Ana Veri:</strong> Stack Overflow Developer Survey 2025 resmi arşivi (<code>2025/results.csv</code>), Python <code>requests</code> ile indirilip <code>zipfile</code> ile doğrulandı (<strong>49.191 satır, 172 sütun</strong>).</li>
          <li><strong>Zenginleştirme:</strong> Dünya Bankası WDI API'sinden <code>wbgapi</code> ile <strong>266 ekonomi</strong> çekildi:
            <ul>
              <li><code>PA.NUS.PPP</code> (SGP dönüşüm faktörü)</li>
              <li><code>NY.GDP.PCAP.CD</code> (Kişi başı GSYİH, Nominal USD)</li>
              <li><code>NY.GDP.PCAP.PP.CD</code> (Kişi başı GSYİH, SGP Int$)</li>
            </ul>
          </li>
        </ul>
      </div>
      <div class="col">
        <div class="box">
          <strong>Neden Doğrudan SGP Çarpanı Kullandık?</strong><br>
          Anketteki <code>ConvertedCompYearly</code> zaten nominal USD'dir. Yerel fiyat düzeyini düzeltmek için:<br>
          <code>SGP_Carpani = GDP_PPP / GDP_USD</code><br>
          (Türkiye için <code>45.288 / 18.599 ≈ 2,435</code>)<br>
          <code>Maas_SGP = Maas_USD × SGP_Carpani</code>
        </div>
        <ul style="margin-top:8px;">
          <li>Ülke isim farkları (<code>Turkey → Turkiye</code>, <code>United States of America → United States</code>, <code>Czech Republic → Czechia</code>) eşleştirme sözlüğüyle bağlandı.</li>
        </ul>
      </div>
    </div>
    <div class="ftr"><span>G08 Yazılım Sektörü Maaş Analizi</span><span>Slayt 3 / 14</span></div>
  </div>

  <!-- SLAYT 4 -->
  <div class="slide">
    <div class="hdr">Bölüm 2 · Veri Temizleme ve Özellik Mühendisliği (Arda Satıcı)</div>
    <h2>Adım Adım Veri Temizleme ve Çoklu Seçim Dönüşümü</h2>
    <div class="ne-yaptik"><strong>Bu Bölümde Ne Yaptık?</strong> Ham anketteki 49.191 kayıttan maaşı boş olanları, öğrenci/emeklileri ve hatalı uç değerleri bölge içi IQR yöntemiyle eleyerek 20.747 temiz kayda ulaştık. Ardından noktalı virgülle ayrılmış dil, veritabanı, bulut ve framework sütunlarını makine öğrenmesinin okuyabileceği 54 adet 0/1 ikili değişkene çevirdik.</div>
    {clean_tbl}
    <ul style="margin-top:8px;">
      <li><strong>Çoklu Seçim Dönüşümü:</strong> <code>LanguageHaveWorkedWith</code> (18), <code>DatabaseHaveWorkedWith</code> (12), <code>PlatformHaveWorkedWith</code> (12) ve <code>WebframeHaveWorkedWith</code> (12) sütunları toplam <strong>54 adet ikili (0/1)</strong> beceri değişkenine ayrıştırıldı.</li>
      <li><strong>Diğer Türetilen Özellikler:</strong> <code>Exp_Years</code>, <code>Remote_Group</code> (Remote/Hybrid/In-person), <code>AI_User</code>, <code>AI_Daily</code>, <code>Maas_Bandi</code>.</li>
    </ul>
    <div class="ftr"><span>G08 Yazılım Sektörü Maaş Analizi</span><span>Slayt 4 / 14</span></div>
  </div>

  <!-- SLAYT 5 -->
  <div class="slide">
    <div class="hdr">Bölüm 3 · Keşifsel Veri Analizi (Arda Satıcı)</div>
    <h2>Türkiye vs. Avrupa ve Benzer Gelirli Ülkeler</h2>
    <div class="ne-yaptik"><strong>Bu Bölümde Ne Yaptık?</strong> Türkiye'deki yazılımcı maaşlarını hem nominal dolar hem de Dünya Bankası SGP (alım gücü) cinsinden Avrupa ortalaması ve benzer gelirli ülkelerle (Brezilya, Meksika) karşılaştırdık.</div>
    <div class="grid2">
      <div class="col">
        {country_tbl}
      </div>
      <div class="col">
        <ul>
          <li><strong>Nominal USD Kıyaslaması:</strong> Türkiye medyanı (<strong>$37.872</strong>), benzer gelirli ülkeler olan Meksika ($35.924) ve Brezilya ($32.767) ile aynı kümede; Doğu Avrupa'dan (Polonya $65.496, Romanya $68.924) geridedir.</li>
          <li><strong>SGP (Alım Gücü) Sürprizi:</strong> Fiyat düzeyi düzeltmesi yapıldığında Türkiye'nin medyanı <strong>92.216 Int$</strong>'a çıkarak Hollanda (96.239 Int$) ve Batı/Kuzey Avrupa ortalamasına (99.780 Int$) yaklaşmaktadır.</li>
          <li><strong>İK Çıkarımı:</strong> Yerel alım gücü yüksek olsa da, küresel uzaktan işler nominal döviz geliri sunduğu için yetenek kaybı yaşanmaktadır.</li>
        </ul>
      </div>
    </div>
    <div class="ftr"><span>G08 Yazılım Sektörü Maaş Analizi</span><span>Slayt 5 / 14</span></div>
  </div>

  <!-- SLAYT 6 -->
  <div class="slide">
    <div class="hdr">Bölüm 3 · Keşifsel Veri Analizi (Arda Satıcı)</div>
    <h2>Deneyim ve Geliştirici Rolüne Göre Maaş Kırılımları</h2>
    <div class="ne-yaptik"><strong>Bu Bölümde Ne Yaptık?</strong> Türkiye'de deneyimin (Junior → Mid → Senior → Lead) maaşı nasıl katladığını ve küresel ölçekte hangi geliştirici rollerinin en yüksek ücreti aldığını Plotly grafikleriyle analiz ettik.</div>
    <div class="grid2">
      <div class="col">
        <p style="font-weight:700; margin:0 0 4px;">Türkiye Deneyim Basamakları</p>
        {exp_tr_tbl}
        <div class="box" style="margin-top:8px;">Türkiye'de Junior'dan (0-2 yıl) Senior/Lead'e (10+ yıl) geçişte medyan maaş <strong>3,3 kat</strong> artmaktadır ($15.149 → $50.496).</div>
      </div>
      <div class="col">
        <p style="font-weight:700; margin:0 0 4px;">Küresel En Yaygın 8 Rol (Medyan USD &amp; SGP)</p>
        {role_tbl}
      </div>
    </div>
    <div class="ftr"><span>G08 Yazılım Sektörü Maaş Analizi</span><span>Slayt 6 / 14</span></div>
  </div>

  <!-- SLAYT 7 -->
  <div class="slide">
    <div class="hdr">Bölüm 3 · Özgün Araştırma Sorusu 1 (Arda Satıcı)</div>
    <h2>Türkiye'de Uzaktan Çalışma Primi Ne Kadar?</h2>
    <div class="ne-yaptik"><strong>Bu Bölümde Ne Yaptık?</strong> Türkiye'deki geliştiricileri çalışma düzenine göre (Yerinde, Hibrit, Uzaktan) gruplayarak uzaktan çalışmanın yarattığı net maaş farkını hem genel örneklemde hem de kıdemli (5+ yıl) geliştiricilerde ölçtük.</div>
    <div class="kpi-row">
      <div class="kpi"><div class="lbl">TR Yerinde (In-person, N=27)</div><div class="val">$25.248</div></div>
      <div class="kpi"><div class="lbl">TR Hibrit (Hybrid, N=38)</div><div class="val">$40.397</div></div>
      <div class="kpi"><div class="lbl">TR Uzaktan (Remote, N=69)</div><div class="val">$42.416</div></div>
      <div class="kpi"><div class="lbl">Genel Uzaktan Primi</div><div class="val">+%68,0</div></div>
    </div>
    <ul>
      <li><strong>Tüm Türkiye Örneklemi:</strong> Uzaktan çalışanların medyan maaşı ($42.416), yerinde ofis çalışanlarının ($25.248) <strong>%68,0</strong> üzerindedir. Hibrit çalışma da ofise kıyasla ciddi bir avantaj (%60,0) sağlamaktadır.</li>
      <li><strong>Kıdemli (5+ Yıl) Geliştiricilerde Durum:</strong>
        <ul>
          <li>Yerinde / Hibrit Kıdemli Medyanı (N=46): <strong>$35.852</strong></li>
          <li>Uzaktan (Remote) Kıdemli Medyanı (N=53): <strong>$50.496</strong> → <strong>+%40,8 Uzaktan Çalışma Primi!</strong></li>
        </ul>
      </li>
      <li>Bu fark, İzmir'deki şirketin neden yalnızca yerel ofis ücretleriyle kıdemli geliştiricileri elinde tutamadığını açıkça kanıtlamaktadır.</li>
    </ul>
    <div class="ftr"><span>G08 Yazılım Sektörü Maaş Analizi</span><span>Slayt 7 / 14</span></div>
  </div>

  <!-- SLAYT 8 -->
  <div class="slide">
    <div class="hdr">Bölüm 3 · Özgün Araştırma Sorusu 2 (Arda Satıcı)</div>
    <h2>Yapay Zeka Araçlarını Kullananlar Daha Yüksek Maaş Alıyor mu?</h2>
    <div class="ne-yaptik"><strong>Bu Bölümde Ne Yaptık?</strong> Yapay zeka araçlarını kullanım sıklığına göre medyan maaşları ve medyan deneyim yıllarını karşılaştırdık; ham verideki yanıltıcı görünümün arkasındaki deneyim etkisini ortaya çıkardık.</div>
    <table>
      <tr><th>YZ Kullanım Sıklığı (Küresel)</th><th>Kişi Sayısı (N)</th><th>Medyan Maaş (USD)</th><th>Medyan Deneyim (Yıl)</th></tr>
      <tr><td>No, and I don't plan to</td><td>2.944</td><td>$84.922</td><td>13,0 yıl</td></tr>
      <tr><td>No, but I plan to soon</td><td>933</td><td>$84.568</td><td>15,0 yıl</td></tr>
      <tr><td>Yes, monthly or infrequently</td><td>2.723</td><td>$83.531</td><td>12,0 yıl</td></tr>
      <tr><td>Yes, weekly</td><td>3.720</td><td>$81.210</td><td>12,0 yıl</td></tr>
      <tr><td>Yes, daily</td><td>9.897</td><td>$80.113</td><td>11,0 yıl</td></tr>
    </table>
    <div class="box">
      <strong>Kritik Bulgu — Deneyim Karıştırıcı Etkisi (Simpson Paradoksu):</strong><br>
      Ham medyanlara bakıldığında günlük YZ kullananlar ($80.113) hiç kullanmayanlardan ($84.922) düşük görünmektedir. Ancak bunun sebebi <strong>daha genç/az deneyimli geliştiricilerin (medyan 11 yıl) YZ'yi daha hızlı benimsemesidir</strong>. Regresyon modelinde ülke ve deneyim sabitlendiğinde YZ kullanımının tek başına büyük bir maaş sıçraması yaratmadığı; asıl farkı bulut, mimari ve deneyim birleşiminin yarattığı görülmüştür.
    </div>
    <div class="ftr"><span>G08 Yazılım Sektörü Maaş Analizi</span><span>Slayt 8 / 14</span></div>
  </div>

  <!-- SLAYT 9 -->
  <div class="slide">
    <div class="hdr">Bölüm 4 · Modelleme - Regresyon (Yalçın Dirican)</div>
    <h2>Log(Maaş) Regresyon Modelleri ve Performans</h2>
    <div class="ne-yaptik"><strong>Bu Bölümde Ne Yaptık?</strong> Ülke, deneyim, rol, çalışma şekli ve 54 beceri değişkenini kullanarak yıllık maaşın logaritmasını tahmin eden 4 farklı regresyon modeli eğittik ve test setinde RMSE, MAE ve R² metrikleriyle kıyasladık.</div>
    <ul>
      <li><strong>Hedef Değişken:</strong> <code>Log_Maas_USD = log1p(ConvertedCompYearly)</code> (sağa çarpık maaş dağılımını normalize etmek için).</li>
      <li><strong>Doğrulama Stratejisi:</strong> Bölge grubuna göre tabakalı <strong>%80 Eğitim / %20 Test</strong> ayrımı; ölçekleme + One-Hot Encoding pipeline'ı.</li>
    </ul>
    {reg_tbl}
    <div class="box">
      <strong>Sonuç:</strong> <strong>Gradient Boosting</strong> (R² = <strong>0.6816</strong>, RMSE_log = 0.4830, MAE = <strong>$26.746</strong>), Baseline medyan modelinin ($48.679 MAE) hatasını %45 azaltarak en başarılı regresyon modeli olmuştur.
    </div>
    <div class="ftr"><span>G08 Yazılım Sektörü Maaş Analizi</span><span>Slayt 9 / 14</span></div>
  </div>

  <!-- SLAYT 10 -->
  <div class="slide">
    <div class="hdr">Bölüm 4 · Modelleme - Sınıflandırma (Yalçın Dirican)</div>
    <h2>Maaş Bandı Sınıflandırması (Düşük / Orta / Yüksek)</h2>
    <div class="ne-yaptik"><strong>Bu Bölümde Ne Yaptık?</strong> Maaşları küresel yüzdelik dilimlere göre Düşük, Orta ve Yüksek olmak üzere 3 sınıfa ayırdık ve bir geliştiricinin hangi ücret bandında yer alacağını tahmin eden sınıflandırma modellerini eğittik.</div>
    <ul>
      <li><strong>Sınıf Eşikleri (Üçtebirlik Dilimler):</strong> <code>Düşük ≤ $60.000</code> · <code>Orta: $60.001 – $108.913</code> · <code>Yüksek &gt; $108.913</code>.</li>
    </ul>
    {clf_tbl}
    <div class="box">
      <strong>Sonuç:</strong> Yüksek boyutlu seyrek one-hot beceri ve ülke özelliklerinde <strong>Logistic Regression</strong> (<strong>%70,34 Doğruluk</strong>, <strong>F1 = 0.7036</strong>), Baseline'ı (%31,95) iki kattan fazla geçerek en iyi sınıflandırıcı olmuştur.
    </div>
    <div class="ftr"><span>G08 Yazılım Sektörü Maaş Analizi</span><span>Slayt 10 / 14</span></div>
  </div>

  <!-- SLAYT 11 -->
  <div class="slide">
    <div class="hdr">Bölüm 4 · Özellik Önemi ve SHAP (Yalçın Dirican)</div>
    <h2>Maaşı En Çok Artıran Beceriler ve SHAP Açıklamaları</h2>
    <div class="ne-yaptik"><strong>Bu Bölümde Ne Yaptık?</strong> Diğer tüm değişkenler sabitken hangi programlama dili veya bulut becerisinin maaşı yüzde kaç artırdığını Ridge katsayılarıyla hesapladık ve Gradient Boosting modelinin kararlarını <code>SHAP TreeExplainer</code> ile açıkladık.</div>
    <div class="grid2">
      <div class="col">
        <p style="font-weight:700; margin:0 0 4px;">Ridge Ceteris-Paribus % Maaş Etkisi</p>
        {skill_tbl}
      </div>
      <div class="col">
        <p style="font-weight:700; margin:0 0 4px;">SHAP (TreeExplainer - Ortalama |SHAP|)</p>
        {shap_tbl}
      </div>
    </div>
    <div class="ftr"><span>G08 Yazılım Sektörü Maaş Analizi</span><span>Slayt 11 / 14</span></div>
  </div>

  <!-- SLAYT 12 -->
  <div class="slide">
    <div class="hdr">Bölüm 5 · Streamlit Karar Destek Arayüzü (Yalçın Dirican)</div>
    <h2>4 Sekmeli İnteraktif Arayüz ve Canlı Demo</h2>
    <div class="ne-yaptik"><strong>Bu Bölümde Ne Yaptık?</strong> Eğittiğimiz en iyi modelleri (<code>model.joblib</code>) ve temizlenmiş veriyi Streamlit tabanlı web uygulamasına bağlayarak İK yöneticilerinin ve geliştiricilerin anlık senaryo testi yapabileceği 4 sekmeli bir karar destek sistemi kurduk.</div>
    <ul>
      <li><strong>Sekme 1 — 📊 Maaş Panosu:</strong> Ülke, rol ve çalışma düzenine göre Nominal USD / SGP dağılımları ve KPI kartları.</li>
      <li><strong>Sekme 2 — 🌍 Ülke Kıyaslama &amp; Tahmin:</strong> Kullanıcının girdiği profile göre tahmini maaş aralığı, maaş bandı olasılıkları ve 7 ülke kıyaslama grafiği.</li>
      <li><strong>Sekme 3 — 🚀 İmza Özellik (Beceri Simülasyonu):</strong> <em>"Şu beceriyi eklersem maaşım ne kadar değişir?"</em> — mevcut profile Kubernetes, AWS, Go vb. eklendiğinde model tahmini ve Ridge marjinal artışı + SHAP grafiği.</li>
      <li><strong>Sekme 4 — 🏢 İK Önerisi, Modeller &amp; Etik:</strong> Yönetici özeti, model metrik tabloları ve etik değerlendirme.</li>
    </ul>
    <div class="box"><strong>Canlı Demo Akışı:</strong> Türkiye'de 7 yıl deneyimli, uzaktan çalışan bir Backend geliştiricinin profiline <code>Kubernetes + AWS</code> eklendiğinde gerçekleşen tahmini maaş sıçraması canlı gösterilecektir.</div>
    <div class="ftr"><span>G08 Yazılım Sektörü Maaş Analizi</span><span>Slayt 12 / 14</span></div>
  </div>

  <!-- SLAYT 13 -->
  <div class="slide">
    <div class="hdr">Bölüm 6 · Yönetime Sayısal Öneri (Yalçın Dirican)</div>
    <h2>İzmir Şirketi İK Direktörüne Ücret Bandı Önerisi</h2>
    <div class="ne-yaptik"><strong>Bu Bölümde Ne Yaptık?</strong> Keşifsel analiz, SGP alım gücü ve uzaktan çalışma primi bulgularını birleştirerek İzmir'deki şirketin kıdemli geliştiricileri elinde tutabilmesi için somut, sayısal bir ücret bandı ve çalışma politikası önerisi oluşturduk.</div>
    <div class="kpi-row">
      <div class="kpi"><div class="lbl">TR Kıdemli Yerinde/Hibrit</div><div class="val">$35.852</div></div>
      <div class="kpi"><div class="lbl">TR Kıdemli Uzaktan (Remote)</div><div class="val">$50.496</div></div>
      <div class="kpi"><div class="lbl">TR Kıdemli Q75 Eşiği</div><div class="val">$72.000</div></div>
      <div class="kpi"><div class="lbl">Batı Avrupa Kıdemli</div><div class="val">$87.011</div></div>
    </div>
    <div class="box">
      <strong>Önerilen Kıdemli Ücret Bandı:</strong> Yıllık <strong>$50.500 – $72.000 USD</strong> (aylık ~$4.200 – $6.000 brüt eşdeğeri) + <strong>Hibrit/Uzaktan çalışma esnekliği</strong>.
    </div>
    <ul style="margin-top:8px;">
      <li><strong>Neden Bu Bant?</strong> $50.496 Türkiye'den uzaktan çalışan kıdemlilerin medyanını yakalar; $72.000 ise en üst %25'lik (Q75) rekabetçi dilimdir.</li>
      <li><strong>SGP Avantajı:</strong> Türkiye'deki kıdemli geliştirici $45.446 ile bile <strong>110.658 Int$</strong> alım gücüne ulaşarak Batı Avrupa kıdemlileriyle (<strong>106.157 Int$</strong>) başa baş yaşam standardı yakalamaktadır; bu bant teklif edildiğinde yurt dışına geçiş cazibesi büyük ölçüde kırılır.</li>
    </ul>
    <div class="ftr"><span>G08 Yazılım Sektörü Maaş Analizi</span><span>Slayt 13 / 14</span></div>
  </div>

  <!-- SLAYT 14 -->
  <div class="slide">
    <div class="hdr">Bölüm 6 · Etik, Sınırlılıklar ve Soru-Cevap (Arda &amp; Yalçın)</div>
    <h2>Etik Değerlendirme, Yanlılıklar ve Kapanış</h2>
    <div class="ne-yaptik"><strong>Bu Bölümde Ne Yaptık?</strong> Model çıktılarının gerçek dünyada sorumlu kullanılabilmesi için anket verisinin temsil sorunlarını, döviz kuru etkisini ve hassas demografik değişkenlerin etik sınırlarını tartıştık.</div>
    <ul>
      <li><strong>Gönüllülük ve Temsil Sorunu:</strong> Stack Overflow anketi gönüllülük esasına dayanır; İngilizce bilen ve küresel ağlara entegre geliştiriciler fazla temsil edildiği için Türkiye'deki yerel piyasa ortalaması olduğundan yüksek görünebilir.</li>
      <li><strong>Öz-Beyan ve Kur/Enflasyon Etkisi:</strong> Maaşlar beyana dayalıdır; yüksek enflasyon dönemlerinde anlık kur değişimleri nominal USD rakamlarını oynatabilir (SGP düzeltmesi bu sapmayı dengeler).</li>
      <li><strong>Hassas Değişkenlerin Kullanımı:</strong> Yaş, eğitim ve ülke gibi değişkenler bireysel ücret ayrımcılığı için değil, yalnızca makroekonomik piyasa kıyaslaması ve adil ücret bandı tasarımı için kullanılmalıdır.</li>
    </ul>
    <div class="box" style="text-align:center; font-size:13pt;"><strong>Teşekkürler! Sorularınızı alabiliriz.</strong><br><span style="font-size:10.5pt;">Teslim Paketi: <code>G08_MaasAnalizi</code> · Arda Satıcı &amp; Yalçın Dirican</span></div>
    <div class="ftr"><span>G08 Yazılım Sektörü Maaş Analizi</span><span>Slayt 14 / 14</span></div>
  </div>

</body>
</html>"""

    out_html = os.path.join(SUNUM_DIR, "G08_Sunum.html")
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(slides_html)
    print("Sunum HTML oluşturuldu:", out_html)


if __name__ == "__main__":
    build_report()
    build_slides()
