# MAT353 Nümerik Analiz Projesi

## PIN Güvenliği için Markov ve Monte Carlo Analizi

Bu çalışma, PIN seçimlerindeki örüntüleri kamuya açık RockYou türevi frekans
verisi üzerinde inceler. Dört ve altı haneli PIN'lerde pozitif frekanslı
kayıtların kesin sırası; daha uzun PIN'lerde birinci mertebeden Markov
puanlarının Monte Carlo kestirimi karşılaştırılır. Bu veri gerçek banka veya
cihaz PIN'lerinin temsili örneklemi değildir; uzun PIN sonuçları gerçek
kullanıcı kırılma olasılığı olarak yorumlanmamalıdır. Proje eğitim ve güvenlik
farkındalığı içindir.

## Kurulum ve çalıştırma

```bash
python -m pip install -e .
python src/deneyler.py
python -m pytest -q
```

Grafik ve CSV deney çıktılarını güncellemek için `python src/deneyler.py`
çalıştırın. Teslim dosyalarını yeniden üretmek için:

```bash
python scripts/rapor_olustur.py
python scripts/sunum_olustur.py
python scripts/notebook_olustur.py
```

`notebooks/MAT353_Demo_Turkce.ipynb` Colab'da tek başına çalışır: yerel
verileri bulamazsa `sr-lab/pin-bank` deposundaki kamuya açık veri dosyalarını
indirir. PIN analiz paneli, veri ve model hücrelerinden sonra çalıştırılabilir;
giriş alanı maskelidir ve PIN hiçbir servise gönderilmez. Colab'da
**Dosya → Not defterini yükle** yoluyla bu `.ipynb` dosyasını açıp
hücreleri sırayla çalıştırın. `MAT353_Demo_Calisan.ipynb` baştan sona
çalıştırılmış örnektir.

## Web arayüzü

`arayuz.py`, projeyi bilgisayarında Streamlit ile açmak istersen kullanılır;
Colab'daki etkileşimli panel için gerekli değildir.

```bash
python -m streamlit run arayuz.py
```

Örnek PIN'ler olarak `1234`, `8492` veya `16022005` kullanılabilir. Analiz,
gerçek sistemdeki deneme sınırını veya kırılma süresini ölçmez.

## Proje yapısı

- `src/veri_yukleyici.py`: PIN frekans dosyalarını okur; sıfır sayımları gözlem
  olarak sıralamaz. Sıfır sayımlı altı haneli diziler destek kümesinde tutulur;
  Markov'daki Laplace öncüllerinden ayrı olarak gözlem sayımına katkı vermez.
- `src/kesin_sayim.py`: gözlenen kısa PIN'leri sıralar.
- `src/markov_modeli.py`: Laplace düzeltmeli Markov geçiş modelini kurar.
- `src/monte_carlo.py`: tekrarlanabilir Monte Carlo tahmini ve belirsizlik
  ölçülerini hesaplar.
- `src/deneyler.py`: deney tablolarını ve Matplotlib grafiklerini üretir.
- `tests/test_temel.py`: veri, sıralama, Markov, Monte Carlo ve arayüz testleri.
- `docs/rapor.pdf`, `docs/sunum.pptx`: teslim raporu ve en fazla 10 slaytlık sunum.
- `notebooks/`: Colab uyumlu demo ve çalıştırılmış örneği.

## Tekrarlanabilirlik

Monte Carlo seed'i `42`, uzun hedeflerde koşu sayısı `10`, koşu başına örnek
sayısı `20.000`'dir. Her bağımsız koşuda `seed + koşu_indeksi` kullanılır;
raporda ortalama, standart sapma ve standart hata gösterilir.
