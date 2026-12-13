from pathlib import Path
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


def sirali_liste_olustur(veriler):
    """Frekansı 0'dan büyük olan PIN'leri en popülerden en aza doğru sıralar."""
    gecerli_pinler = [(pin, frekans) for pin, frekans in veriler.items() if frekans > 0]
    gecerli_pinler.sort(key=lambda eleman: eleman[1], reverse=True)
    return gecerli_pinler


def hedef_analiz_et(hedef_pin, veriler):
    """Hedef PIN'in kesin sırasını, ampirik olasılığını ve yüzdelik dilimini hesaplar."""
    sirali_liste = sirali_liste_olustur(veriler)
    toplam_frekans = sum(veriler.values())
    uzay_boyutu = 10 ** len(hedef_pin)

    for indeks, (pin, frekans) in enumerate(sirali_liste):
        if pin == hedef_pin:
            sira = indeks + 1
            olasilik = frekans / toplam_frekans if toplam_frekans > 0 else 0.0
            yuzde_dilim = (sira / uzay_boyutu) * 100.0
            return {
                "pin": hedef_pin,
                "bulundu": True,
                "frekans": frekans,
                "sira": sira,
                "olasilik": olasilik,
                "yuzde_dilim": yuzde_dilim,
            }

    return {
        "pin": hedef_pin,
        "bulundu": False,
        "frekans": 0,
        "sira": uzay_boyutu,
        "olasilik": 0.0,
        "yuzde_dilim": 100.0,
    }


def coklu_hedef_analiz_et(hedef_pinler, veriler):
    """Birden fazla hedef PIN'in kesin sırasını tek sıralama geçişiyle O(1) sürede döndürür."""
    sirali_liste = sirali_liste_olustur(veriler)
    toplam_frekans = sum(veriler.values())
    sira_haritasi = {pin: (indeks + 1, frekans) for indeks, (pin, frekans) in enumerate(sirali_liste)}

    sonuclar = []
    for hedef_pin in hedef_pinler:
        uzay_boyutu = 10 ** len(hedef_pin)
        if hedef_pin in sira_haritasi:
            sira, frekans = sira_haritasi[hedef_pin]
            olasilik = frekans / toplam_frekans if toplam_frekans > 0 else 0.0
            yuzde_dilim = (sira / uzay_boyutu) * 100.0
            sonuclar.append({
                "pin": hedef_pin,
                "bulundu": True,
                "frekans": frekans,
                "sira": sira,
                "olasilik": olasilik,
                "yuzde_dilim": yuzde_dilim,
            })
        else:
            sonuclar.append({
                "pin": hedef_pin,
                "bulundu": False,
                "frekans": 0,
                "sira": uzay_boyutu,
                "olasilik": 0.0,
                "yuzde_dilim": 100.0,
            })

    return sonuclar


def ilk_k_kutlesi(veriler, k=500):
    """En popüler ilk k PIN'in toplam kullanım içindeki kümülatif olasılık kütlesini döndürür."""
    sirali_liste = sirali_liste_olustur(veriler)
    toplam_frekans = sum(veriler.values())
    if toplam_frekans == 0:
        return 0.0

    ilk_k_toplam = sum(frekans for _, frekans in sirali_liste[:k])
    return ilk_k_toplam / toplam_frekans


def beklenen_sira_hesapla(veriler, k_sinir=1000):
    """Tüm PIN uzayının kesin olasılık dağılımından beklenen sırayı (E[Sıra]) hesaplar."""
    baslangic = time.perf_counter()
    sirali_liste = sirali_liste_olustur(veriler)
    frekanslar = np.array([frekans for _, frekans in sirali_liste], dtype=np.float64)
    olasiliklar = frekanslar / np.sum(frekanslar)
    siralar = np.arange(1, len(olasiliklar) + 1, dtype=np.float64)

    beklenen_sira = float(np.sum(siralar * olasiliklar))
    ilk_k_kutle = float(np.sum(olasiliklar[: min(k_sinir, len(olasiliklar))]))
    sure_ms = (time.perf_counter() - baslangic) * 1000.0

    return {
        "uzay_boyutu": len(olasiliklar),
        "beklenen_sira": beklenen_sira,
        "ilk_k_kutle": ilk_k_kutle,
        "sure_ms": sure_ms,
    }


if __name__ == "__main__":
    dort_hane = veri_yukle(4)
    print("1234:", hedef_analiz_et("1234", dort_hane))
    print("8492:", hedef_analiz_et("8492", dort_hane))
    print("İlk 500 kütle (M_500):", round(ilk_k_kutlesi(dort_hane, k=500), 6))
    print("4 Hane Kesin Beklenen Sıra:", beklenen_sira_hesapla(dort_hane))