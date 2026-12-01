# Veri Sözlüğü (Data Dictionary) - G08 Yazılım Sektörü Maaş Analizi

Bu doküman, projede kullanılan **Stack Overflow Developer Survey 2025** ana veri seti ile **Dünya Bankası (World Bank - WDI)** makroekonomik zenginleştirme değişkenlerini ve türetilen özellikleri açıklamaktadır.

## 1. Ana Veri Seti: Stack Overflow Developer Survey 2025 (`so_survey_2025.csv`)
- **Kaynak:** `https://survey.stackoverflow.co/2025` (StackExchange/Survey resmi arşivi, 49.191 satır, 172 sütun)
- **Kapsam:** Küresel yazılım geliştirici anketi (gönüllülük ve beyana dayalı).

| Değişken Adı | Veri Tipi | Açıklama | Projede Kullanımı |
| :--- | :--- | :--- | :--- |
| `ResponseId` | Integer | Anonim katılımcı kimliği | Tekil kayıt takibi |
| `MainBranch` | Kategorik | Profesyonel geliştirici mi, öğrenci/hobi mi? | Hedef kitle filtreleme |
| `Age` | Kategorik | Yaş aralığı (örn. `25-34 years old`) | Demografik analiz & etik tartışma |
| `EdLevel` | Kategorik | En yüksek eğitim düzeyi | Regresyon/sınıflandırma özelliği |
| `Employment` | Kategorik | Çalışma durumu (`Employed`, `Independent contractor...`) | Tam zamanlı / serbest çalışan filtresi |
| `WorkExp` | Sayısal | Toplam profesyonel iş deneyimi (yıl) | Ana deneyim özelliği (eksikse `YearsCode` ile desteklenir) |
| `YearsCode` | Sayısal/Metin | Toplam kodlama deneyimi (yıl) | Deneyim tamamlayıcı değişken |
| `DevType` | Kategorik | Ana geliştirici rolü (örn. `Developer, full-stack`, `AI/ML engineer`) | Rol kırılımı, model özelliği, arayüz filtresi |
| `OrgSize` | Kategorik | Şirket büyüklüğü (örn. `100 to 499 employees`) | Şirket ölçeği kontrol değişkeni |
| `RemoteWork` | Kategorik | Çalışma düzeni (`Remote`, `Hybrid...`, `In-person`, `Your choice...`) | Uzaktan çalışma primi analizi & model özelliği |
| `Country` | Kategorik | Katılımcının yaşadığı ülke | Ülke kıyaslaması ve Dünya Bankası birleştirme anahtarı |
| `Currency` | Kategorik | Maaşın beyan edildiği para birimi | Veri doğrulama |
| `CompTotal` | Sayısal | Yerel para biriminde toplam yıllık brüt ücret | Ham ücret kontrolü |
| `ConvertedCompYearly` | Sayısal | Stack Overflow tarafından nominal USD'ye çevrilmiş yıllık toplam maaş | **Ana hedef değişken** (temizleme sonrası `log(Maas_USD)`) |
| `LanguageHaveWorkedWith` | Çoklu Seçim (`;`) | Kullanılan programlama dilleri (Python, JavaScript, Rust, Go vb.) | İkili (0/1) beceri değişkenlerine dönüştürülür |
| `DatabaseHaveWorkedWith` | Çoklu Seçim (`;`) | Kullanılan veritabanları (PostgreSQL, Redis, MongoDB vb.) | İkili (0/1) beceri değişkenlerine dönüştürülür |
| `PlatformHaveWorkedWith` | Çoklu Seçim (`;`) | Kullanılan bulut/platform araçları (AWS, Docker, Kubernetes vb.) | İkili (0/1) beceri değişkenlerine dönüştürülür |
| `WebframeHaveWorkedWith` | Çoklu Seçim (`;`) | Kullanılan web framework'leri (React, Next.js, FastAPI vb.) | İkili (0/1) beceri değişkenlerine dönüştürülür |
| `AISelect` | Kategorik | Yapay zeka araçları kullanım sıklığı (`Yes, I use AI tools daily` vb.) | Özgün soru: YZ kullanımı–maaş ilişkisi & ikili özellik |
| `AIAgents` | Kategorik | Yapay zeka ajanları kullanım durumu | Ek YZ analizi |
| `JobSat` | Sayısal (0-10) | İş tatmini puanı | Keşifsel analiz / ek bağlam |

## 2. Zenginleştirme Kaynağı: Dünya Bankası Göstergeleri (`world_bank_indicators.csv`)
- **Kaynak:** Dünya Bankası World Development Indicators (`wbgapi` Python paketi, en güncel yıl `mrv=1`)

| Değişken / Gösterge Kodu | Veri Tipi | Açıklama | Projede Kullanımı |
| :--- | :--- | :--- | :--- |
| `economy` | Metin (ISO-3) | Ülke ISO-3 kodu (örn. `TUR`, `DEU`, `USA`) | Referans kodu |
| `Country` | Metin | Dünya Bankası ülke adı (Stack Overflow adlarıyla eşleştirilir) | Birleştirme anahtarı |
| `PA.NUS.PPP` | Sayısal | Satın Alma Gücü Paritesi (SGP) dönüşüm faktörü (Yerel Para / Uluslararası $) | Ülke fiyat düzeyi referansı |
| `NY.GDP.PCAP.CD` | Sayısal | Kişi başı GSYİH (Nominal USD) | Benzer gelirli ülke gruplaması & SGP çarpanı |
| `NY.GDP.PCAP.PP.CD` | Sayısal | Kişi başı GSYİH (SGP - Uluslararası $) | Benzer gelirli ülke gruplaması & SGP çarpanı |

## 3. Türetilen ve Modellenen Değişkenler (`so_2025_cleaned.parquet` / `.csv`)

| Değişken Adı | Tip | Formül / Tanım |
| :--- | :--- | :--- |
| `SGP_Carpani` | Sayısal | `NY.GDP.PCAP.PP.CD / NY.GDP.PCAP.CD` (Nominal USD'yi SGP Uluslararası Dolar'a çevirme çarpanı; örn. Türkiye için ~2.43) |
| `Maas_SGP` | Sayısal | `ConvertedCompYearly * SGP_Carpani` (Satın alma gücüne göre düzeltilmiş yıllık maaş, Int$) |
| `Log_Maas_USD` | Sayısal | `np.log1p(ConvertedCompYearly)` (Regresyon hedef değişkeni) |
| `Log_Maas_SGP` | Sayısal | `np.log1p(Maas_SGP)` (SGP bazlı regresyon karşılaştırma hedefi) |
| `Maas_Bandi` | Kategorik | Nominal USD maaşının küresel/bölgesel yüzdelik dilimlere göre 3 sınıfı: `Düşük`, `Orta`, `Yüksek` |
| `Region_Group` | Kategorik | `Türkiye`, `Avrupa (Batı/Kuzey)`, `Avrupa (Doğu/Güney)`, `Benzer Gelirli Ülkeler`, `Kuzey Amerika`, `Diğer` |
| `Remote_Group` | Kategorik | Sadeleştirilmiş çalışma şekli: `Remote`, `Hybrid`, `In-person` |
| `AI_User` | İkili (0/1) | `AISelect` yanıtı `"Yes..."` olanlar için `1`, diğerleri `0` |
| `AI_Daily` | İkili (0/1) | `AISelect == "Yes, I use AI tools daily"` olanlar için `1`, diğerleri `0` |
| `lang_*`, `db_*`, `plat_*`, `web_*` | İkili (0/1) | En sık kullanılan diller, veritabanları, bulut/platformlar ve framework'ler için one-hot (0/1) göstergeler |
