from pathlib import Path
import sys

# Doğrudan çalıştırmalarda import hatasını önlemek için yol ayarı
SRC_DIZINI = Path(__file__).resolve().parent
PROJE_KOK_DIZINI = SRC_DIZINI.parent
for yol in (str(SRC_DIZINI), str(PROJE_KOK_DIZINI)):
    if yol not in sys.path:
        sys.path.insert(0, yol)

import matplotlib.pyplot as plt
import numpy as np
from exact_enum import sirali_liste_olustur


def grafik1_yakinsama_ciz(yakinsama_sonuclari, k, kayit_yolu):
    """Şekil 1: Örneklem sayısına göre Monte Carlo ilk-k kütle tahmininin yakınsaması."""
    ornekler = [s["ornek_sayisi"] for s in yakinsama_sonuclari]
    ortalamalar = [s["tahmin_ortalama"] * 100.0 for s in yakinsama_sonuclari]
    sapmalar = [s["std_sapma"] * 100.0 for s in yakinsama_sonuclari]
    gercek = yakinsama_sonuclari[0]["gercek_kutle"] * 100.0

    plt.figure(figsize=(8, 4.8))
    plt.errorbar(ornekler, ortalamalar, yerr=sapmalar, fmt="-o", capsize=5, label="Monte Carlo Tahmini (±1 Std)")
    plt.axhline(y=gercek, color="red", linestyle="--", label=f"Kesin Sayım Gerçek Değer (%{gercek:.2f})")
    plt.xscale("log")
    plt.xlabel("Örneklem Sayısı (N - Logaritmik Ölçek)")
    plt.ylabel(f"İlk {k} PIN Kümülatif Kütlesi (%)")
    plt.title(f"4 Haneli Uzayda Monte Carlo Yakınsama Analizi (k={k})")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(kayit_yolu, dpi=300)
    plt.close()


def grafik2_kumulatif_ciz(alti_hane_veriler, kayit_yolu):
    """Şekil 2: 6 haneli uzayda frekans sıralı saldırı vs düzgün rastgele saldırı."""
    sirali_liste = sirali_liste_olustur(alti_hane_veriler)
    toplam_frekans = sum(alti_hane_veriler.values())
    uzay_boyutu = 10 ** 6

    deneme_sayilari = []
    akilli_yuzde = []
    rastgele_yuzde = []
    birikimli = 0

    for indeks, (_, frekans) in enumerate(sirali_liste):
        birikimli += frekans
        sira = indeks + 1
        if sira % 1000 == 0 or sira == 1 or sira == len(sirali_liste):
            deneme_sayilari.append(sira)
            akilli_yuzde.append((birikimli / toplam_frekans) * 100.0)
            rastgele_yuzde.append((sira / uzay_boyutu) * 100.0)

    plt.figure(figsize=(8, 4.8))
    plt.plot(deneme_sayilari, akilli_yuzde, label="Frekans Sıralı Saldırı (Gerçek Dağılım)")
    plt.plot(deneme_sayilari, rastgele_yuzde, linestyle="--", label="Rastgele Tekdüze Tahmin (Teorik)")
    plt.xlabel("Deneme Sayısı (Tahmin Sırası)")
    plt.ylabel("Kırılan Kullanıcı Oranı (%)")
    plt.title("6 Haneli PIN Uzayında Kümülatif Kırılma Başarısı")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(kayit_yolu, dpi=300)
    plt.close()


def grafik3_sira_karsilastirma_ciz(mc_sonuclari, kayit_yolu):
    """Şekil 3: 8 ve 12 haneli örnek şifrelerin logaritmik ölçekte sıra karşılaştırması."""
    etiketler = [f"{s['pin']}\n({s['hane']} hane)" for s in mc_sonuclari]
    siralar = [s["tahmini_sira"] for s in mc_sonuclari]

    plt.figure(figsize=(9, 4.8))
    cubuklar = plt.bar(etiketler, siralar, color=["#d9534f", "#f0ad4e", "#5bc0de", "#d9534f", "#5cb85c"])
    plt.yscale("log")
    plt.ylabel("Tahmini Sıra (Logaritmik Ölçek - Düşük = Zayıf)")
    plt.title("8 ve 12 Haneli Örnek PIN'lerin Monte Carlo Sıra Tahminleri")
    plt.grid(True, axis="y", alpha=0.3)

    for cubuk in cubuklar:
        yukseklik = cubuk.get_height()
        plt.text(cubuk.get_x() + cubuk.get_width() / 2.0, yukseklik, f"{int(yukseklik):,}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(kayit_yolu, dpi=300)
    plt.close()


def grafik4_hata_ve_sure_ciz(yakinsama_sonuclari, kayit_yolu):
    """Şekil 4: Log-log eksende O(N^-1/2) hata eğrisi ve CPU çalışma süresi."""
    ornek_dizi = np.array([s["ornek_sayisi"] for s in yakinsama_sonuclari], dtype=np.float64)
    std_dizi = np.array([s["std_sapma"] for s in yakinsama_sonuclari], dtype=np.float64)
    hata_dizi = np.array([s["mutlak_hata"] for s in yakinsama_sonuclari], dtype=np.float64)
    sure_dizi = np.array([s["sure_ms"] for s in yakinsama_sonuclari], dtype=np.float64)

    teorik_egri = std_dizi[0] * np.sqrt(ornek_dizi[0] / ornek_dizi)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

    ax1.loglog(ornek_dizi, std_dizi, "o-", label=r"Deneysel Std. Sapma ($\sigma$)")
    ax1.loglog(ornek_dizi, hata_dizi, "s-", label=r"Mutlak Hata $|\hat{M} - M|$")
    ax1.loglog(ornek_dizi, teorik_egri, "--", color="red", label=r"Teorik $O(N^{-1/2})$ Eğimi")
    ax1.set_xlabel("Örneklem Sayısı N (Log Ölçek)")
    ax1.set_ylabel("Hata Büyüklüğü (Log Ölçek)")
    ax1.set_title("Monte Carlo Hata Azalma Hızı (Log-Log)")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend()

    ax2.plot(ornek_dizi, sure_dizi, "d-", color="#2e7d32")
    ax2.set_xscale("log")
    ax2.set_xlabel("Örneklem Sayısı N (Log Ölçek)")
    ax2.set_ylabel("Ortalama Çalışma Süresi (ms)")
    ax2.set_title("Örneklem Sayısına Göre CPU Süresi (O(N))")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(kayit_yolu, dpi=300)
    plt.close()


def grafik5_kesin_vs_mc_ciz(karsilastirma_satirlari, kayit_yolu):
    """Şekil 5: 4 ve 6 haneli uzaylarda Kesin Sayım vs Monte Carlo bağıl hata ve süre kıyası."""
    mc_satirlar = [r for r in karsilastirma_satirlari if r["yontem"] != "Kesin Sayım"]
    kesin_4 = next(r for r in karsilastirma_satirlari if r["hane"] == 4 and r["yontem"] == "Kesin Sayım")
    kesin_6 = next(r for r in karsilastirma_satirlari if r["hane"] == 6 and r["yontem"] == "Kesin Sayım")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    for hane, renk, isaret in [(4, "#1f77b4", "o-"), (6, "#ff7f0e", "s-")]:
        alt = [r for r in mc_satirlar if r["hane"] == hane]
        n_degerleri = [r["ornek_sayisi"] for r in alt]
        bagil_hatalar = [r["bagil_hata_yuzde"] for r in alt]
        sureler = [r["sure_ms"] for r in alt]

        ax1.loglog(n_degerleri, bagil_hatalar, isaret, color=renk, label=f"{hane} Hane MC Bağıl Hata (%)")
        ax2.loglog(n_degerleri, sureler, isaret, color=renk, label=f"{hane} Hane MC Süresi")

    ax2.axhline(kesin_4["sure_ms"], color="#1f77b4", linestyle="--", label=f"4 Hane Kesin Sayım ({kesin_4['sure_ms']:.2f} ms)")
    ax2.axhline(kesin_6["sure_ms"], color="#ff7f0e", linestyle="--", label=f"6 Hane Kesin Sayım ({kesin_6['sure_ms']:.2f} ms)")

    ax1.set_xlabel("Örneklem Sayısı N (Log Ölçek)")
    ax1.set_ylabel("Bağıl Hata (%) [Log Ölçek]")
    ax1.set_title("Kesin Sayıma Göre MC Yakınsama Hatası (4 vs 6 Hane)")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(loc="lower left")

    ax2.set_xlabel("Örneklem Sayısı N (Log Ölçek)")
    ax2.set_ylabel("Çalışma Süresi (ms) [Log Ölçek]")
    ax2.set_title("Kesin Sayım vs Monte Carlo Hesaplama Maliyeti")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(loc="center right", fontsize=8)

    plt.tight_layout()
    plt.savefig(kayit_yolu, dpi=300)
    plt.close()