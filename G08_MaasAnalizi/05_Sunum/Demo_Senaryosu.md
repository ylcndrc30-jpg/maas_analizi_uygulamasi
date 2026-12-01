# G08 Canlı Demo ve Video (`G08_Demo.mp4`) Çekim Senaryosu

## 20 Dakikalık Sunum İş Bölümü
- **Arda Satıcı (0–10. dk):** Problem & İK Senaryosu, Veri Edinme & SGP Zenginleştirmesi, Keşifsel Analiz (Türkiye vs Avrupa, Uzaktan Çalışma Primi, YZ Kullanımı).
- **Yalçın Dirican (10–20. dk):** Modelleme (Regresyon, Sınıflandırma, SHAP), Streamlit Canlı Demo, İK Ücret Bandı Önerisi & Etik Tartışma, Soru-Cevap.

## `G08_Demo.mp4` Ekran Kaydı Adımları (2-3 dakika)
1. Terminalde `streamlit run G08_MaasAnalizi/02_Kod/app.py` çalıştırın.
2. **Sekme 1 (Maaş Panosu):** Ülke = `Turkey`, Ölçüt = `Nominal USD` ve `SGP` geçişini gösterin ($37,872 vs 92,216 Int$).
3. **Sekme 2 (Ülke Kıyaslama & Tahmin):** `Turkey`, `7 yıl`, `Developer, back-end`, `Remote` seçip tahmini maaşı ve 7 ülke kıyaslama grafiğini gösterin.
4. **Sekme 3 (İmza Özellik - Beceri Simülasyonu):** Mevcut becerilere `Kubernetes` ve `AWS` ekleyerek maaş artışını ve SHAP grafiğini gösterin.
5. **Sekme 4 (İK Önerisi & Etik):** Kıdemli ücret bandı önerisini ($50,500 – $72,000) ve model metriklerini özetleyin.
