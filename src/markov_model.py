import numpy as np
from data_loader import veri_yukle


def markov_egit(veri_listesi, alfa=1.0):
    """Laplace düzeltmeli 1. derece Markov başlangıç vektörü ve 10x10 geçiş matrisi eğitir."""
    baslangic_sayac = np.zeros(10, dtype=np.float64)
    gecis_sayac = np.zeros((10, 10), dtype=np.float64)

    for veriler in veri_listesi:
        for pin, frekans in veriler.items():
            baslangic_sayac[int(pin[0])] += frekans
            for i in range(len(pin) - 1):
                mevcut_rakam = int(pin[i])
                sonraki_rakam = int(pin[i + 1])
                gecis_sayac[mevcut_rakam][sonraki_rakam] += frekans

    baslangic_olasilik = (baslangic_sayac + alfa) / (np.sum(baslangic_sayac) + 10.0 * alfa)
    satir_toplamlari = np.sum(gecis_sayac, axis=1, keepdims=True)
    gecis_olasilik = (gecis_sayac + alfa) / (satir_toplamlari + 10.0 * alfa)

    return baslangic_olasilik, gecis_olasilik


def pin_log_puani(pin, baslangic_olasilik, gecis_olasilik):
    """Verilen PIN'in doğal logaritma uzayındaki Markov olasılık puanını hesaplar."""
    toplam_log = float(np.log(baslangic_olasilik[int(pin[0])]))
    for i in range(len(pin) - 1):
        toplam_log += float(np.log(gecis_olasilik[int(pin[i])][int(pin[i + 1])]))
    return toplam_log


def pin_duz_olasilik(pin, baslangic_olasilik, gecis_olasilik):
    """Doğrudan olasılık çarpımı (float64 underflow karşılaştırması için)."""
    olasilik = float(baslangic_olasilik[int(pin[0])])
    for i in range(len(pin) - 1):
        olasilik *= float(gecis_olasilik[int(pin[i])][int(pin[i + 1])])
    return olasilik


def sifirinci_derece_egit(veri_listesi, alfa=1.0):
    """Alternatif model: Rakam bağımlılığını yok sayan 0. derece (i.i.d.) dağılım."""
    rakam_sayac = np.zeros(10, dtype=np.float64)
    for veriler in veri_listesi:
        for pin, frekans in veriler.items():
            for karakter in pin:
                rakam_sayac[int(karakter)] += frekans
    return (rakam_sayac + alfa) / (np.sum(rakam_sayac) + 10.0 * alfa)


def sifirinci_derece_log_puani(pin, tekil_olasilik):
    """0. derece bağımsız rakam modeline göre log-olasılık puanı."""
    return float(sum(np.log(tekil_olasilik[int(k)]) for k in pin))


if __name__ == "__main__":
    dort = veri_yukle(4)
    alti = veri_yukle(6)
    pi, P = markov_egit([dort, alti], alfa=1.0)
    print("Başlangıç vektörü toplamı:", np.sum(pi))
    print("0. satır geçiş toplamı:", np.sum(P[0]))
    print("12345678 log puanı:", round(pin_log_puani("12345678", pi, P), 4))
    print("83910472 log puanı:", round(pin_log_puani("83910472", pi, P), 4))