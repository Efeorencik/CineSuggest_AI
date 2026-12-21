# 🎬 CineSuggest AI

MovieLens 20M veri seti üzerinde çalışan film öneri sistemi. Üç farklı yaklaşımı
aynı değerlendirme düzeneğinde karşılaştırır ve Streamlit ile interaktif bir demo sunar.

| Model | Yaklaşım |
|---|---|
| **Popülerlik (Baseline)** | En çok kullanıcıya ulaşmış filmler. Yeni kullanıcılar (cold start) için de kullanılır. |
| **Tür Temelli (Content-Based)** | Kullanıcının tür profili ile filmin türleri arasındaki kosinüs benzerliği × log(popülerlik). |
| **İşbirlikçi Filtreleme (Item-CF)** | Film-film benzerliği: "Bu filmi izleyenler şunları da izledi." Aşırı aktif kullanıcıların etkisi `1/√n` ile azaltılır. |

## Sonuçlar

Her kullanıcının (en az 5 etkileşimi olan) filmlerinin %20'si test için saklandı,
modeller kalan veriyle eğitildi ve rastgele seçilen 2.825 test kullanıcısında ölçüldü:

| Model | Precision@10 | Recall@10 | HitRate@10 |
|---|---:|---:|---:|
| **İşbirlikçi Filtreleme (Item-CF)** | **0.065** | **0.102** | **0.322** |
| Tür Temelli (Content-Based) | 0.027 | 0.044 | 0.192 |
| Popülerlik (Baseline) | 0.031 | 0.043 | 0.191 |

Item-CF, en az bir doğru öneri yaptığı kullanıcı oranında (HitRate) baseline'ın
yaklaşık **1,7 katına**, Precision@10'da yaklaşık **2,1 katına** ulaşıyor. Item-CF'nin
`alpha` parametresi ve kullanıcı ağırlığı, test bölmesinden farklı bir doğrulama
bölmesinde (`seed=7`) seçildi. Raporlanan sonuçlar `seed=42` bölmesine aittir.

> **Not:** Bu sonuçlar `tag.csv` üzerindeki *etiketleme* etkileşimleriyle
> (7.801 kullanıcı, 174.844 kullanıcı-film çifti) elde edildi. `data/rating.csv`
> eklendiğinde sistem otomatik olarak **4 ve üzeri puanları** kullanır (aşağıya bakın).

## Kurulum

```bash
git clone https://github.com/Efeorencik/CineSuggest_AI.git
cd CineSuggest_AI
pip install -r requirements.txt
```

Gerekli veri dosyaları (`movie.csv`, `tag.csv`, `link.csv`, `genome_tags.csv`) `data/` klasöründe hazır.

### (İsteğe bağlı) Puan verisini eklemek

`rating.csv` (20M puan, ~500 MB) GitHub'ın dosya boyutu sınırını aştığı için repoda yok.
Puan tabanlı modeli kullanmak için:

1. [MovieLens 20M](https://grouplens.org/datasets/movielens/20m/) veya
   [Kaggle sürümünü](https://www.kaggle.com/datasets/grouplens/movielens-20m-dataset) indirin.
2. `rating.csv` dosyasını `data/` klasörüne koyun.

Kodda başka bir değişiklik gerekmez. Dosya bulunursa otomatik olarak kullanılır.

## Kullanım

```bash
# Demo uygulaması
streamlit run app.py

# Modelleri karşılaştır (sonuçlar results/metrics.csv dosyasına yazılır)
python evaluate.py
python evaluate.py --k 10 --users 0 --test-size 0.2   # tüm test kullanıcıları
```

Uygulamada:
- **Kullanıcıya Öneri:** User ID ve yöntem seçilir. Kullanıcının izleme geçmişi ve en sevdiği türler gösterilir.
  Geçmişi olmayan kullanıcılar için otomatik olarak popüler filmler önerilir (cold start).
- **Benzer Filmler:** Seçilen filme Item-CF ile en benzer 10 film listelenir.
- Öneriler IMDb bağlantılarıyla birlikte gelir.

## Proje Yapısı

```
├── app.py              # Streamlit arayüzü
├── recommender.py      # Veri yükleme + Popularity, Genre, Item-CF modelleri
├── evaluate.py         # Train/test bölme ve Precision/Recall/HitRate@K
├── results/
│   └── metrics.csv     # Son değerlendirme çıktısı
├── data/               # MovieLens CSV dosyaları
├── CineSuggest AI.ipynb  # İlk keşifsel veri hazırlama notebook'u
└── CineSuggest AI.pptx   # Proje sunumu
```

## Teknik Notlar

- **Bellek dostu Item-CF:** 27 bin × 27 bin'lik benzerlik matrisi hiç oluşturulmaz.
  Skorlar seyrek matris çarpımı ile `(u · Xᵀ) · X` şeklinde hesaplanır. Bu yüzden
  20M puanlık veride de çalışır.
- **Görülen filmler elenir:** Kullanıcının etkileşime girdiği filmler hiçbir modelde önerilmez.
- **Teknolojiler:** Python, pandas, NumPy, SciPy (sparse), Streamlit.
