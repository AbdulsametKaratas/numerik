from pathlib import Path
import random
import sys
import unittest
import numpy as np

PROJE_KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJE_KOK / "src"))

from data_loader import veri_yukle
from exact_enum import hedef_analiz_et, ilk_k_kutlesi
from markov_model import markov_egit, pin_duz_olasilik, pin_log_puani
from mc_estimator import importance_sampling_sira_tahmini, mc_sira_tahmin_et


class TestPinAnalizSistemi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        random.seed(42)
        np.random.seed(42)
        cls.dort_hane = veri_yukle(4)
        cls.alti_hane = veri_yukle(6)
        cls.pi, cls.P = markov_egit([cls.dort_hane, cls.alti_hane], alfa=1.0)

    def test_01_veri_seti_uzay_boyutlari(self):
        """4 haneli uzayda 10.000 ve 6 haneli uzayda 1.000.000 kayıt yüklendiğini doğrular."""
        self.assertEqual(len(self.dort_hane), 10000)
        self.assertEqual(len(self.alti_hane), 1000000)

    def test_02_markov_olasilik_aksiyomlari(self):
        """Başlangıç vektörü ve tüm geçiş matrisi satırlarının toplamının 1.0 olduğunu doğrular."""
        self.assertAlmostEqual(float(np.sum(self.pi)), 1.0, places=10)
        for satir in range(10):
            self.assertAlmostEqual(float(np.sum(self.P[satir])), 1.0, places=10)
        self.assertTrue(np.all(self.P > 0.0))

    def test_03_kesin_sayim_siralamasi_ve_kutle(self):
        """En popüler PIN '1234'ün 1. sırada olduğunu ve M_500 kütlesini doğrular."""
        sonuc = hedef_analiz_et("1234", self.dort_hane)
        self.assertTrue(sonuc["bulundu"])
        self.assertEqual(sonuc["sira"], 1)
        kutle = ilk_k_kutlesi(self.dort_hane, k=500)
        self.assertAlmostEqual(kutle, 0.311956, places=5)

    def test_04_log_uzayi_tutarliligi(self):
        """Kısa PIN'lerde ln(düz çarpım) ile log-puan toplamının makine hassasiyetinde eşitliğini doğrular."""
        pin = "2580"
        duz = pin_duz_olasilik(pin, self.pi, self.P)
        log_p = pin_log_puani(pin, self.pi, self.P)
        self.assertAlmostEqual(float(np.log(duz)), log_p, places=12)

    def test_05_uniform_mc_sinir_ve_monotonluk(self):
        """Uniform Monte Carlo tahmininin [1, 10^L] aralığında kaldığını ve zayıf şifreyi öne koyduğunu doğrular."""
        zayif = mc_sira_tahmin_et("12345678", self.pi, self.P, ornek_sayisi=5000)
        guclu = mc_sira_tahmin_et("83910472", self.pi, self.P, ornek_sayisi=5000)
        self.assertGreaterEqual(zayif["tahmini_sira"], 1)
        self.assertLessEqual(guclu["tahmini_sira"], 10 ** 8)
        self.assertLess(zayif["tahmini_sira"], guclu["tahmini_sira"])

    def test_06_importance_sampling_sinir_kontrolu(self):
        """Alternatif yöntem Importance Sampling çıktısının geçerli aralıkta olduğunu doğrular."""
        sonuc = importance_sampling_sira_tahmini("83910472", self.pi, self.P, ornek_sayisi=5000)
        self.assertGreaterEqual(sonuc["tahmini_sira"], 1)
        self.assertLessEqual(sonuc["tahmini_sira"], 10 ** 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)