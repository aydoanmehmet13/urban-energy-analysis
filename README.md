# 🏙️ Çapraz Şehir Bina Enerji Verimliliği & Karbon Risk Analizi (NYC vs. Chicago)

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/XAI-SHAP-blueviolet)](https://shap.readthedocs.io/)
[![Proje Türü](https://img.shields.io/badge/Tür-Akademik%20Ders%20Projesi-2ea44f)](#)

> 🔗 **Canlı Uygulama (Streamlit Cloud):** [https://nyc-chicago-energy.streamlit.app/](https://nyc-chicago-energy.streamlit.app/)

Bu çalışma, **kentsel veri madenciliği ve makine öğrenmesi** kapsamında geliştirilmiş **akademik bir ders projesidir**. Proje, **New York City (Local Law 84)** ve **Chicago (Energy Benchmarking)** 2023 yılı resmi bina enerji verilerini kullanarak **veri sızıntısından arındırılmış (leak-free)** fiziksel modellerle bina enerji yoğunluğunu (**Site EUI, kWh/m²**) ve yüksek karbon riskini tahmin eder; şehirler arası transfer öğrenme (*Domain Shift*), SVM şehir parmak izi ve SHAP açıklanabilir yapay zeka analizleri sunar.

---

## 📊 Veri Seti ve Metodoloji

* **Toplam Temiz Bina (2023):** `31.164` (`28.684` NYC | `2.480` Chicago)
* **Yüksek Risk Eşiği (Küresel Q75):** `279.5 kWh/m²`
* **Sızıntısız Fiziksel Girdiler:** Tüketim sonrası oluşan `energy_star_score` ve `ghg_intensity` gibi değişkenler bilinçli olarak dışarıda bırakılmış; yalnızca 4 temel fiziksel özellik kullanılmıştır:
  * `log_gfa_m2` — Logaritmik kapalı alan
  * `building_age` — Bina yaşı (2023 referanslı)
  * `is_campus` — Çoklu bina / kampüs durumu
  * `property_group` — Standartlaştırılmış 9 kullanım kategorisi

---

## 🔬 Temel Deneysel Bulgular

### 1. Eşit Örneklem Kontrol Deneyi (NYC vs. Chicago Domain Shift)
Veri hacmi farkının (28,6k vs. 2,4k) çapraz şehir transferi üzerindeki etkisini ayrıştırmak için NYC eğitim seti Chicago ile birebir aynı boyuta (`N = 1.984`) indirilerek kontrol deneyi yapılmıştır:

| Eğitim Grubu | Eğitim (N) | Test Şehri | RF $R^2$ | RF ROC-AUC | RBF SVC ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **NYC (Tam)** | 22.947 | NYC | 0.0856 | 0.6859 | 0.6822 |
| **NYC (Tam)** | 22.947 | Chicago | **0.1829** | **0.6938** | **0.7132** |
| **NYC (Eşitlenmiş)** | 1.984 | NYC | 0.0684 | 0.6624 | 0.6615 |
| **NYC (Eşitlenmiş)** | 1.984 | Chicago | **0.0358** | **0.6601** | **0.6511** |
| **Chicago (Tam)** | 1.984 | NYC | -0.0387 | 0.5677 | 0.6032 |
| **Chicago (Tam)** | 1.984 | Chicago | 0.1944 | 0.7138 | 0.7113 |

* **Sonuç:** NYC'nin büyük veri hacmi genelleme gücünü artırsa da, eşit örneklemde (`1.984` vs. `1.984`) bile **NYC → Chicago** transferi **Chicago → NYC** transferini açık ara geçmektedir. Asimetrinin temel nedeni yalnızca satır sayısı değil, NYC'nin daha geniş yapı stoğu çeşitliliğidir (Chicago verisinde `Warehouse & Industrial` sınıfı bulunmamaktadır).

### 2. SVM Şehir Parmak İzi Analizi (NYC = 0 vs. Chicago = 1)

| Senaryo | Model | Balanced Acc | Chicago F1 | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: |
| A: Yalnızca Fiziksel | Linear SVC | 0.7067 | 0.2837 | 0.7935 |
| A: Yalnızca Fiziksel | RBF SVC | 0.7591 | 0.2968 | 0.8173 |
| B: Fiziksel + Site EUI | Linear SVC | 0.7134 | 0.2888 | 0.7981 |
| B: Fiziksel + Site EUI | RBF SVC | 0.7760 | 0.3222 | **0.8413** |
| C: Dengeli 1:1 (Fiziksel + EUI) | Linear SVC | 0.7097 | 0.7067 | 0.7980 |
| C: Dengeli 1:1 (Fiziksel + EUI) | RBF SVC | 0.7732 | **0.7899** | 0.8303 |

* **Sonuç:** Fiziksel özelliklere `Site EUI` eklendiğinde RBF SVC `ROC-AUC` skorunun `0.8173` → `0.8413` seviyesine yükselmesi iki kentin enerjisel olarak da ayrıştığını gösterir. 1:1 dengeli kontrol deneyinde (Senaryo C) `Chicago F1` skorunun `0.3222`'den `0.7899`'a sıçraması, Senaryo B'deki düşük F1'in sınıf dengesizliğinden kaynaklandığını doğrular.

---

## 🖥️ Web Uygulaması Özellikleri (`app.py`)

1. **🔮 Bina Simülatörü:** Aynı fiziksel binanın NYC ve Chicago modellerindeki anlık Site EUI tahminini, ibreli risk göstergelerini (*Gauge Chart*) ve yıllık MWh farkını kıyaslar.
2. **🗺️ Veri Keşfi & Harita (EDA):** Şehir ve kategori filtreli interaktif harita, kutu grafikleri, yapım dönemi trendi ve filtrelenen veriyi CSV indirme desteği sunar.
3. **📊 Modeller & Çapraz Transfer:** SVM ölçekleme deneyi, şehir içi regresyon/sınıflandırma kıyaslamaları, 2×2 transfer ısı haritaları, eşit örneklem kontrolü ve şehir parmak izi sonuçlarını içerir.
4. **🧠 SHAP & Politika Önerileri:** Şehir bazlı SHAP önem grafikleri, beeswarm dağılımları ve belediyeler için veriye dayalı dönüşüm öncelikleri sunar.

---

## 👥 Proje Ekibi ve İş Planı (Görev Dağılımı)

Bu akademik proje iki kişilik ekip çalışmasıyla aşağıdaki iş paketleri doğrultusunda geliştirilmiştir:

| Ekip Üyesi | GitHub | Sorumluluk Alanları ve İş Paketleri |
| :--- | :--- | :--- |
| **Mehmet Aydoğan** | [@aydoanmehmet13](https://github.com/aydoanmehmet13) | • Modelleme mimarisi ve `train.py` eğitim pipeline'ının geliştirilmesi<br>• Çapraz şehir transfer öğrenme, eşit örneklem kontrolü ve SVM şehir parmak izi deneyleri<br>• SHAP açıklanabilirlik (XAI) analizleri<br>• İnteraktif Streamlit web arayüzü (`app.py`) ve bulut yayını (deployment) |
| **Ali Eren Balıkçı** | [@alierenbalikci599-netizen](https://github.com/alierenbalikci599-netizen) | • NYC (LL84) ve Chicago (2023) ham veri setlerinin temini, temizlenmesi ve şema eşleştirmesi<br>• Keşifsel veri analizi (EDA), aykırı değer analizi ve kategori standardizasyonu<br>• İstatistiksel bulguların yorumlanması ve kentsel enerji politikası çıkarımları<br>• Akademik raporlama, literatür/metodoloji doğrulaması ve sunum hazırlığı |

---

## 📁 Proje Yapısı

```text
urban-energy-analysis/
├── app.py                  # 4 sekmeli interaktif Streamlit web uygulaması
├── train.py                # 7 adımlı model eğitimi, kontrol deneyleri ve SHAP pipeline'ı
├── requirements.txt        # Bulut ve yerel kurulum bağımlılıkları
├── data/processed/         # Temizlenmiş NYC & Chicago 2023 birleşik veri seti
├── models/                 # Sıkıştırılmış 6 adet eğitilmiş .joblib modeli
└── reports/
    ├── tables/             # 8 adet deneysel sonuç CSV tablosu
    └── figures/            # SVM parmak izi ve SHAP beeswarm grafikleri
```

---

## 🚀 Yerel Kurulum ve Çalıştırma

```bash
git clone [https://github.com/aydoanmehmet13/urban-energy-analysis.git](https://github.com/aydoanmehmet13/urban-energy-analysis.git)
cd urban-energy-analysis
pip install -r requirements.txt
streamlit run app.py
```

Modelleri ve tüm rapor tablolarını sıfırdan yeniden üretmek için:
```bash
python train.py
```