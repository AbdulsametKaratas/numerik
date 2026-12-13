from pathlib import Path
import random
import sys
import time

# Doğrudan çalıştırmalarda import hatasını önlemek için yol ayarı
SRC_DIZINI = Path(__file__).resolve().parent
PROJE_KOK_DIZINI = SRC_DIZINI.parent
for yol in (str(SRC_DIZINI), str(PROJE_KOK_DIZINI)):
    if yol not in sys.path:
        sys.path.insert(0, yol)

import numpy as np
from data_loader import veri_yukle
from exact_enum import (
    beklenen_sira_hesapla,
    coklu_hedef_analiz_et,
    ilk_k_kutlesi,
    sirali_liste_olustur,
)
from markov_model import markov_egit, pin_log_puani


def rastgele_pin_uret(hane):
    """[0, 9] aralığından düzgün (uniform) rastgele hane uzunluğunda PIN üretir."""
    return "".join(str(random.randint(0, 9)) for _ in range(hane))


def mc_sira_tahmin_et(hedef_pin, baslangic_olasilik, gecis_olasilik, ornek_sayisi=20000):
    """Uniform Monte Carlo örneklemesiyle geniş uzaylarda sıra ve yüzdelik dilim tahmin eder."""
    hane = len(hedef_pin)
    hedef_puan = pin_log_puani(hedef_pin, baslangic_olasilik, gecis_olasilik)

    daha_iyi_sayac = 0
    for _ in range(ornek_sayisi):
        aday_pin = rastgele_pin_uret(hane)
        if pin_log_puani(aday_pin, baslangic_olasilik, gecis_olasilik) >= hedef_puan:
            daha_iyi_sayac += 1

    oran = daha_iyi_sayac / ornek_sayisi
    tahmini_sira = max(1, int(oran * (10 ** hane)))

    return {
        "pin": hedef_pin,
        "hane": hane,
        "hedef_puan": hedef_puan,
        "tahmini_sira": tahmini_sira,
        "yuzde_dilim": oran * 100.0,
    }


def importance_sampling_sira_tahmini(hedef_pin, baslangic_olasilik, gecis_olasilik, ornek_sayisi=20000):
    """Alternatif Yöntem: Adayları Markov öneri dağılımından üreten Önem Örneklemesi (IS)."""
    hane = len(hedef_pin)
    hedef_puan = pin_log_puani(hedef_pin, baslangic_olasilik, gecis_olasilik)
    rakamlar = np.arange(10)
    log_uniform = -hane * np.log(10.0)
    agirlik_toplami = 0.0

    for _ in range(ornek_sayisi):
        ilk = int(np.random.choice(rakamlar, p=baslangic_olasilik))
        secilen = [ilk]
        log_q = float(np.log(baslangic_olasilik[ilk]))

        for _ in range(hane - 1):
            sonraki = int(np.random.choice(rakamlar, p=gecis_olasilik[secilen[-1]]))
            log_q += float(np.log(gecis_olasilik[secilen[-1]][sonraki]))
            secilen.append(sonraki)

        if log_q >= hedef_puan:
            agirlik_toplami += float(np.exp(log_uniform - log_q))

    oran = agirlik_toplami / ornek_sayisi
    tahmini_sira = max(1, int(round(oran * (10 ** hane))))

    return {
        "pin": hedef_pin,
        "hane": hane,
        "tahmini_sira": tahmini_sira,
        "yuzde_dilim": oran * 100.0,
    }


def mc_yakinsama_testi(veriler, k=500, ornek_sayilari=None, tekrar=20):
    """4 haneli uzayda örneklem sayısına göre yakınsama hatası ve CPU süresini ölçer."""
    if ornek_sayilari is None:
        ornek_sayilari = [100, 500, 1000, 5000, 10000, 50000]

    gercek_kutle = ilk_k_kutlesi(veriler, k)
    sirali_liste = sirali_liste_olustur(veriler)
    ilk_k_kumesi = {pin for pin, _ in sirali_liste[:k]}

    pinler = [pin for pin, _ in sirali_liste]
    frekanslar = np.array([frek for _, frek in sirali_liste], dtype=np.float64)
    olasiliklar = frekanslar / np.sum(frekanslar)

    sonuclar = []
    for n in ornek_sayilari:
        tekrar_tahminleri = []
        tekrar_sureleri_ms = []

        for _ in range(tekrar):
            basla = time.perf_counter()
            secilenler = np.random.choice(pinler, size=n, replace=True, p=olasiliklar)
            isabet = sum(1 for s in secilenler if s in ilk_k_kumesi)
            tahmin = isabet / n
            bitis = time.perf_counter()

            tekrar_tahminleri.append(tahmin)
            tekrar_sureleri_ms.append((bitis - basla) * 1000.0)

        ortalama = float(np.mean(tekrar_tahminleri))
        sapma = float(np.std(tekrar_tahminleri))
        ort_sure = float(np.mean(tekrar_sureleri_ms))

        sonuclar.append({
            "ornek_sayisi": n,
            "gercek_kutle": gercek_kutle,
            "tahmin_ortalama": ortalama,
            "std_sapma": sapma,
            "mutlak_hata": abs(ortalama - gercek_kutle),
            "sure_ms": ort_sure,
        })

    return sonuclar


def mc_beklenen_sira_karsilastir(veriler, hane, ornek_sayilari=None, k_sinir=1000, seed=42):
    """Belirli bir uzayda Kesin Sayım ile farklı N değerlerindeki MC beklenen sıra tahminini kıyaslar."""
    if ornek_sayilari is None:
        ornek_sayilari = [1000, 10000, 50000, 100000]

    kesin = beklenen_sira_hesapla(veriler, k_sinir=k_sinir)
    gercek_sira = kesin["beklenen_sira"]

    sirali_liste = sirali_liste_olustur(veriler)
    frekanslar = np.array([frekans for _, frekans in sirali_liste], dtype=np.float64)
    olasiliklar = frekanslar / np.sum(frekanslar)
    siralar = np.arange(1, len(olasiliklar) + 1, dtype=np.float64)

    rng = np.random.default_rng(seed)
    satirlar = [
        {
            "hane": hane,
            "yontem": "Kesin Sayım",
            "ornek_sayisi": kesin["uzay_boyutu"],
            "beklenen_sira": round(gercek_sira, 2),
            "ilk_k_kutle_yuzde": round(kesin["ilk_k_kutle"] * 100.0, 4),
            "bagil_hata_yuzde": 0.0,
            "sure_ms": round(kesin["sure_ms"], 4),
        }
    ]

    for n in ornek_sayilari:
        basla = time.perf_counter()
        secilen_indeksler = rng.choice(len(olasiliklar), size=n, replace=True, p=olasiliklar)
        ornek_siralar = siralar[secilen_indeksler]
        mc_beklenen = float(np.mean(ornek_siralar))
        mc_ilk_k = float(np.mean(ornek_siralar <= k_sinir))
        sure_ms = (time.perf_counter() - basla) * 1000.0

        bagil_hata = abs(mc_beklenen - gercek_sira) / gercek_sira * 100.0
        satirlar.append({
            "hane": hane,
            "yontem": f"Monte Carlo (N={n})",
            "ornek_sayisi": n,
            "beklenen_sira": round(mc_beklenen, 2),
            "ilk_k_kutle_yuzde": round(mc_ilk_k * 100.0, 4),
            "bagil_hata_yuzde": round(bagil_hata, 4),
            "sure_ms": round(sure_ms, 4),
        })

    return satirlar


def ornek_pin_kesin_vs_mc_karsilastir(
    hedef_pinler,
    dort_hane,
    alti_hane,
    baslangic_olasilik,
    gecis_olasilik,
    ornek_sayisi=20000,
):
    """4 ve 6 haneli örnek PIN'ler için Kesin Sayım sırası ile MC sıra tahminini karşılaştırır."""
    dort_pinler = [p for p in hedef_pinler if len(p) == 4]
    alti_pinler = [p for p in hedef_pinler if len(p) == 6]

    kesin_harita = {}
    for sonuc in coklu_hedef_analiz_et(dort_pinler, dort_hane):
        kesin_harita[sonuc["pin"]] = sonuc
    for sonuc in coklu_hedef_analiz_et(alti_pinler, alti_hane):
        kesin_harita[sonuc["pin"]] = sonuc

    karsilastirma = []
    for pin in hedef_pinler:
        kesin = kesin_harita[pin]
        mc = mc_sira_tahmin_et(pin, baslangic_olasilik, gecis_olasilik, ornek_sayisi=ornek_sayisi)
        dilim_farki = abs(kesin["yuzde_dilim"] - mc["yuzde_dilim"])

        karsilastirma.append({
            "pin": pin,
            "hane": len(pin),
            "uzay_boyutu": 10 ** len(pin),
            "kesin_sira": kesin["sira"],
            "kesin_yuzde_dilim": round(kesin["yuzde_dilim"], 4),
            "mc_tahmini_sira": mc["tahmini_sira"],
            "mc_yuzde_dilim": round(mc["yuzde_dilim"], 4),
            "dilim_farki_yuzde": round(dilim_farki, 4),
        })

    return karsilastirma


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    dort = veri_yukle(4)
    alti = veri_yukle(6)
    pi, P = markov_egit([dort, alti], alfa=1.0)
    print("8 hane MC:", mc_sira_tahmin_et("83910472", pi, P, ornek_sayisi=20000))
    print("8 hane IS:", importance_sampling_sira_tahmini("83910472", pi, P, ornek_sayisi=20000))
    print("\nÖrnek PIN Kıyaslaması (4 ve 6 Hane):")
    for satir in ornek_pin_kesin_vs_mc_karsilastir(["1234", "2580", "145361"], dort, alti, pi, P):
        print(" ", satir)