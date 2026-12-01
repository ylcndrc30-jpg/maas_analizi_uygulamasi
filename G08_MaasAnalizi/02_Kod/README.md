# G08 Yazılım Sektörü Maaş Analizi

**Ders:** Yönetim Bilişim Sistemleri · 2026-2027 Güz Yarıyılı · P8 / G08  
**Üyeler:** Arda Satıcı (24430040003) & Yalçın Dirican (24430040029)

## Proje Amacı
İzmir'deki 200 kişilik bir yazılım şirketinin İK direktörünün, yurt dışına uzaktan çalışmaya kaybettiği kıdemli geliştiricileri elinde tutabilmesi için **rekabetçi bir ücret bandı** belirlemek.

## Klasör Yapısı
- `01_Veri/`: Ham ve temizlenmiş veri setleri, Dünya Bankası göstergeleri, `veri_cekme.ipynb`, `veri_sozlugu.md`
- `02_Kod/`: Veri temizleme, keşifsel analiz, modelleme script/notebook'ları ve Streamlit `app.py`
- `03_Model/`: Eğitilmiş en iyi regresyon, sınıflandırma ve SHAP meta verilerini içeren `model.joblib`
- `04_Rapor/`: `G08_FinalRapor.docx` / `.pdf` ve analiz grafikleri
- `05_Sunum/`: `G08_Sunum.pdf` ve demo materyalleri

## Kurulum ve Çalıştırma
```bash
pip install -r requirements.txt
streamlit run app.py
```
