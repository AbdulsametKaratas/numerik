import csv
from pathlib import Path
import random
import sys

# Doğrudan çalıştırmalarda import hatasını önlemek için yol ayarı
SRC_DIZINI = Path(__file__).resolve().parent
PROJE_KOK_DIZINI = SRC_DIZINI.parent
for yol in (str(SRC_DIZINI), str(PROJE_KOK_DIZINI)):
    if yol not in sys.path:
        sys.path.insert(0, yol)

import numpy as np
from data_loader import PROJE_KOK, veri_yukle
from exact_enum import coklu_hedef_analiz_et
from markov_model import (
    markov_egit,
    pin_duz_olasilik,
    pin_log_puani,
    sifirinci_derece_egit,
    sifirinci_derece_log_puani,
)
from mc_estimator import (
    importance_sampling_sira_tahmini,
    mc_beklenen_sira_karsilastir,
    mc_sira_tahmin_et,
    mc_yakinsama_testi,
    ornek_pin_kesin_vs_mc_karsilastir,
)
from visualization import (
    grafik1_yakinsama_ciz,
    grafik2_kumulatif_ciz,
    grafik3_sira_karsilastirma_ciz,
    grafik4_hata_ve_sure_ciz,
    grafik5_kesin_vs_mc_ciz,
)

TOP_K = 500
SONUC_KLASORU = PROJE_KOK / "results"


def csv_yaz(dosya_yolu, basliklar, satirlar):
    """Verilen başlık ve satır listesini UTF-8 CSV olarak kaydeder."""
    with open(dosya_yolu, "w", newline="", encoding="utf-8") as f:
        yazici = csv.writer(f)
        yazici.writerow(basliklar)
        yazici.writerows(satirlar)


def sayisal_hassasiyet_analizi(pi_vektoru, gecis_matrisi, csv_yolu):
    """Düz çarpım ile log-uzayı taşma (float64 underflow) karşılaştırması yapar."""
    uzunluklar = [4, 10, 50, 100, 250, 310, 320, 500]
    satirlar = []

    print("\n--- Sayısal Hassasiyet Analizi (Float64 Underflow vs Log-Uzayı) ---")
    for L in uzunluklar:
        ornek_pin = ("1234" * ((L // 4) + 1))[:L]
        duz = pin_duz_olasilik(ornek_pin, pi_vektoru, gecis_matrisi)
        log_p = pin_log_puani(ornek_pin, pi_vektoru, gecis_matrisi)
        durum = "UNDERFLOW (0.0)" if duz == 0.0 else "Normal"
        satirlar.append([L, f"{duz:.6e}", round(log_p, 4), durum])
        print(f"  L={L:<3} | Düz Çarpım: {duz:<14.6e} | Log Puanı: {log_p:<10.4f} | {durum}")

    csv_yaz(csv_yolu, ["hane_L", "duz_carpim_P", "log_puani_lnP", "durum"], satirlar)


def tum_deneyleri_calistir():
    random.seed(42)
    np.random.seed(42)
    SONUC_KLASORU.mkdir(parents=True, exist_ok=True)

    print("1. Veri setleri yükleniyor ve modeller eğitiliyor...")
    dort_hane = veri_yukle(4)
    alti_hane = veri_yukle(6)
    pi_vektoru, gecis_matrisi = markov_egit([dort_hane, alti_hane], alfa=1.0)
    tekil_olasilik = sifirinci_derece_egit([dort_hane, alti_hane], alfa=1.0)

    print("\n2. Kesin Sayım Örnekleri (4 ve 6 Hane):")
    kesin_sonuclar = coklu_hedef_analiz_et(["1234", "2580", "8492"], dort_hane) + coklu_hedef_analiz_et(
        ["123456", "145361", "904817"], alti_hane
    )
    for s in kesin_sonuclar:
        print(" ", s)
    csv_yaz(
        SONUC_KLASORU / "kesin_sayim_sonuclar.csv",
        ["pin", "hane", "frekans", "sira", "olasilik", "yuzde_dilim"],
        [[s["pin"], len(s["pin"]), s["frekans"], s["sira"], round(s["olasilik"], 8), round(s["yuzde_dilim"], 4)] for s in kesin_sonuclar],
    )

    print(f"\n3. Yakınsama, Hata Eğrisi ve CPU Süresi Testi (TOP_K={TOP_K}, tekrar=20)...")
    yakinsama = mc_yakinsama_testi(dort_hane, k=TOP_K, tekrar=20)
    for y in yakinsama:
        print(" ", y)
    csv_yaz(
        SONUC_KLASORU / "yakinsama_ve_sure.csv",
        ["ornek_sayisi", "gercek_kutle", "tahmin_ortalama", "std_sapma", "mutlak_hata", "sure_ms"],
        [
            [
                y["ornek_sayisi"],
                round(y["gercek_kutle"], 6),
                round(y["tahmin_ortalama"], 6),
                round(y["std_sapma"], 6),
                round(y["mutlak_hata"], 6),
                round(y["sure_ms"], 4),
            ]
            for y in yakinsama
        ],
    )
    grafik1_yakinsama_ciz(yakinsama, TOP_K, SONUC_KLASORU / "fig1_yakinsama.png")
    grafik2_kumulatif_ciz(alti_hane, SONUC_KLASORU / "fig2_kumulatif_kutle.png")
    grafik4_hata_ve_sure_ciz(yakinsama, SONUC_KLASORU / "fig4_hata_ve_sure.png")

    print("\n4. 4 ve 6 Hane Kesin Sayım vs Monte Carlo Kıyaslaması:")
    genel_karsilastirma = mc_beklenen_sira_karsilastir(dort_hane, hane=4) + mc_beklenen_sira_karsilastir(alti_hane, hane=6)
    for r in genel_karsilastirma:
        print(
            f"  [{r['hane']} Hane] {r['yontem']:<22} | E[Sıra]={r['beklenen_sira']:>10,.2f} | "
            f"İlk-1000=%{r['ilk_k_kutle_yuzde']:5.2f} | Hata=%{r['bagil_hata_yuzde']:5.2f} | Süre={r['sure_ms']:6.2f} ms"
        )
    csv_yaz(
        SONUC_KLASORU / "kesin_vs_mc_4_6_hane.csv",
        ["hane", "yontem", "ornek_sayisi", "beklenen_sira", "ilk_1000_kutle_yuzde", "bagil_hata_yuzde", "sure_ms"],
        [
            [r["hane"], r["yontem"], r["ornek_sayisi"], r["beklenen_sira"], r["ilk_k_kutle_yuzde"], r["bagil_hata_yuzde"], r["sure_ms"]]
            for r in genel_karsilastirma
        ],
    )
    grafik5_kesin_vs_mc_ciz(genel_karsilastirma, SONUC_KLASORU / "fig5_kesin_vs_mc_4_6_hane.png")

    print("\n5. Örnek PIN Bazlı Kesin Sayım Sırası vs Monte Carlo Sıra Tahmini:")
    pin_karsilastirma = ornek_pin_kesin_vs_mc_karsilastir(
        ["1234", "2580", "8492", "123456", "145361", "904817"],
        dort_hane,
        alti_hane,
        pi_vektoru,
        gecis_matrisi,
        ornek_sayisi=20000,
    )
    for r in pin_karsilastirma:
        print(
            f"  PIN: {r['pin']:<6} ({r['hane']} hane) | Kesin Sıra: {r['kesin_sira']:>7,} (%{r['kesin_yuzde_dilim']:6.2f}) | "
            f"MC Tahmini Sıra: {r['mc_tahmini_sira']:>7,} (%{r['mc_yuzde_dilim']:6.2f}) | Dilim Farkı: %{r['dilim_farki_yuzde']:.2f}"
        )
    csv_yaz(
        SONUC_KLASORU / "ornek_pin_kesin_vs_mc_sira.csv",
        ["pin", "hane", "uzay_boyutu", "kesin_sira", "kesin_yuzde_dilim", "mc_tahmini_sira", "mc_yuzde_dilim", "dilim_farki_yuzde"],
        [
            [
                r["pin"],
                r["hane"],
                r["uzay_boyutu"],
                r["kesin_sira"],
                r["kesin_yuzde_dilim"],
                r["mc_tahmini_sira"],
                r["mc_yuzde_dilim"],
                r["dilim_farki_yuzde"],
            ]
            for r in pin_karsilastirma
        ],
    )

    print("\n6. Geniş Uzaylar (8 ve 12 Hane) & Alternatif Yöntem Kıyaslaması:")
    test_pinleri = ["12345678", "19982005", "83910472", "123456789012", "749201856392"]
    mc_sonuclari = []
    karsilastirma_satirlar = []

    for p in test_pinleri:
        umc = mc_sira_tahmin_et(p, pi_vektoru, gecis_matrisi, ornek_sayisi=20000)
        imp = importance_sampling_sira_tahmini(p, pi_vektoru, gecis_matrisi, ornek_sayisi=20000)
        log_p0 = sifirinci_derece_log_puani(p, tekil_olasilik)
        mc_sonuclari.append(umc)
        karsilastirma_satirlar.append([
            p,
            len(p),
            round(log_p0, 4),
            round(umc["hedef_puan"], 4),
            umc["tahmini_sira"],
            round(umc["yuzde_dilim"], 4),
            imp["tahmini_sira"],
            round(imp["yuzde_dilim"], 4),
        ])
        print(
            f"  {p} -> 0.Der LogP: {log_p0:.2f} | 1.Der LogP: {umc['hedef_puan']:.2f} | "
            f"Uniform MC: {umc['tahmini_sira']:,} | Imp. Sampling: {imp['tahmini_sira']:,}"
        )

    grafik3_sira_karsilastirma_ciz(mc_sonuclari, SONUC_KLASORU / "fig3_mc_sira_karsilastirma.png")
    csv_yaz(
        SONUC_KLASORU / "mc_ve_alternatif_sonuclar.csv",
        ["pin", "hane", "log_p_0_derece", "log_p_1_derece", "uniform_mc_sira", "uniform_mc_dilim", "is_sira", "is_dilim"],
        karsilastirma_satirlar,
    )

    sayisal_hassasiyet_analizi(pi_vektoru, gecis_matrisi, SONUC_KLASORU / "sayisal_hassasiyet.csv")
    print(f"\nTüm deneyler ve 5 grafik başarıyla '{SONUC_KLASORU}' klasörüne kaydedildi!")


if __name__ == "__main__":
    tum_deneyleri_calistir()