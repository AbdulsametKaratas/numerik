from pathlib import Path

PROJE_KOK = Path(__file__).resolve().parent.parent
VARSAYILAN_VERI_KLASORU = PROJE_KOK / "data"


def dosya_oku(dosya_yolu):
    """Tek bir PIN frekans dosyasını (UTF-16 veya UTF-8) okur ve {pin: frekans} döndürür."""
    veriler = {}
    yol = Path(dosya_yolu)

    with open(yol, "rb") as ham_dosya:
        ilk_iki_bayt = ham_dosya.read(2)

    kodlama = "utf-16" if ilk_iki_bayt in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"

    with open(yol, "r", encoding=kodlama, errors="ignore") as dosya:
        for satir in dosya:
            parcalar = satir.strip().replace(",", " ").split()
            if len(parcalar) != 2:
                continue
            pin, frekans = parcalar[0], parcalar[1]
            if pin.isdigit() and frekans.isdigit():
                veriler[pin] = veriler.get(pin, 0) + int(frekans)

    return veriler


def veri_yukle(hane, veri_klasoru=None):
    """data/ klasöründeki dosyalardan belirtilen hane uzunluğundaki PIN kayıtlarını toplar."""
    klasor = Path(veri_klasoru) if veri_klasoru is not None else VARSAYILAN_VERI_KLASORU
    sonuc = {}

    if not klasor.exists():
        raise FileNotFoundError(f"Veri klasörü bulunamadı: {klasor}")

    for dosya_yolu in sorted(klasor.iterdir()):
        if dosya_yolu.is_file() and dosya_yolu.suffix.lower() in (".txt", ".csv"):
            gecici = dosya_oku(dosya_yolu)
            for pin, sayi in gecici.items():
                if len(pin) == hane:
                    sonuc[pin] = sonuc.get(pin, 0) + sayi

    return sonuc


if __name__ == "__main__":
    dort = veri_yukle(4)
    alti = veri_yukle(6)
    print(f"4 haneli benzersiz PIN sayısı: {len(dort):,} | Toplam frekans: {sum(dort.values()):,}")
    print(f"6 haneli benzersiz PIN sayısı: {len(alti):,} | Toplam frekans: {sum(alti.values()):,}")