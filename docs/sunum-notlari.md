# Sunum notları

Proje boyunca slayta girebilecek bulgular. Her adımda güncellenir ve ilgili kodla aynı commit'e eklenir.

- **[Ölçüm]**: kendi loglarımızda / çıktılarımızda gördüğümüz
- **[Kaynak]**: yayımlanmış bir kaynağa dayanan (bağlantısı en altta)
- **[Doğrulanacak]**: henüz ölçmediğimiz; slayta ölçmeden konmaz

---

## 1. Veri seti

- **[Ölçüm]** Roboflow Universe'te 3 aday Türk plaka seti incelendi:
  - Ana aday (kemalkilicaslan, ~3.500 görüntü) Roboflow'dan kaldırılmıştı; aynı verinin başka bir hesaptaki kopyası (tr-plaka-recognition) kullanıldı.
  - "TR" (Atahan Sürücü, 540 görüntü) bilinçli olarak dışarıda bırakıldı: 4 versiyonunun hepsi 416x416'ya esnetilmiş, plakalar birkaç piksellik şeritlere iniyor.
  - Birleştirilen iki set: tr-plaka-recognition (3.500 görüntü, augmentation yok, orijinal çözünürlük) ve Turkish Number Plates v2 (2.246 kaynak fotoğraf, eğitimde 3 kat augmentation, 640x640'a esnetilmiş, bazı yabancı plakalar var).
- **[Ölçüm]** Birleşik set: train 8.007 görüntü / 10.916 plaka, val 581 / 668, test 372 / 468 (`results/dataset_summary.csv`).
- **[Ölçüm]** Sızıntı önlemi: her setin kendi bölmesi korundu (augmented kopyalar eğitimde kaldı). Parmak izi (dHash) kontrolü, **orijinal bölmelerin kendi içinde** eğitim görüntüsünün neredeyse aynısı olan 24 val/test görüntüsü buldu ve çıkardı.
- **[Ölçüm]** tr-plaka-recognition'ın test bölmesi sadece 5 görüntüydü; valid ile birleştirilip fotoğraf grupları bazında ikiye bölündü (175/175).
- **[Ölçüm]** Gizlilik: görüntülerin bir kısmında arabam.com filigranı ve okunabilir plakalar var; önizleme görseli public repoya konmadı.
- **[Ölçüm]** Mühendislik kararı: görüntüler veri hazırlarken bir kez 640 piksele indirildi. YOLO `imgsz=640` ile zaten bu boyuta indiriyor, yani model aynı veriyi görüyor; ama disk önbelleği ~69 GB'tan ~1 GB'a, epoch süresi 73 sn'den 47 sn'ye düştü.
- **[Ölçüm]** tr-plaka-recognition'da 3.500 dosyanın yalnızca 8'inin adı plakanın kendisi (ör. `06bar467`), hepsi train bölmesinde. OCR testi için doğru cevap kaynağı olamadı; test plakaları elle etiketlendi (bölüm 6).

## 2. Eğitim

- **[Ölçüm]** Transfer learning: COCO ön-eğitimli ağırlıklardan başlandı (708 parçanın 696'sı aktarıldı; aktarılmayanlar 80 sınıflı çıkış katmanı). 1. epoch'ta bile val mAP50 = 0,909.
- **[Ölçüm]** Ortak ayarlar: imgsz 640, batch 32, en fazla 100 epoch, patience 20, seed 0, deterministic, disk önbelleği. Optimizer Ultralytics'in her model için önerdiği.
- **[Ölçüm]** Tekrarlanabilirlik: RAM önbelleğinin deterministik olmadığı Ultralytics uyarısından fark edildi; disk önbelleğine geçildi.
- **[Ölçüm]** YOLO26n: en iyi sonuç 60. epoch, erken durma 80. epoch (~58 dk, ~20 dk kazanç). Val: P 0,950, R 0,949, mAP50 0,980, mAP50-95 0,831. 2,39 M parametre, 5,4 GFLOPs, 5,3 MB.
- **[Ölçüm]** YOLO11n: erken durmadı, 100 epoch'un hepsini koştu (~65 dk); en iyi sonuç 94. epoch. Val: P 0,952, R 0,941, mAP50 0,977, mAP50-95 0,824. 2,60 M parametre, 6,4 GFLOPs, 5,3 MB.
- **[Ölçüm]** Yakınsama hızı: YOLO26n en iyi mAP50-95 değerinin %99'una **46. epoch'ta**, YOLO11n **74. epoch'ta** ulaştı. 1. epoch'taki mAP50: YOLO26n 0,909, YOLO11n 0,863. En iyi modele ulaşma süresi: YOLO26n ~42 dk (60 epoch x 42 sn), YOLO11n ~58 dk (94 epoch x 37 sn). Epoch başına daha yavaş olmasına rağmen YOLO26n en iyi sonuca daha kısa sürede ulaştı.
- **[Ölçüm]** Doğrulama setinde iki model çok yakın (YOLO26n mAP50-95'te +0,007, recall'da +0,008 önde). 581 görüntüde bu fark rastlantı olabilir; asıl karşılaştırma test setinde.

## 3. Test seti sonuçları (`results/detection/test_metrics.csv`)

Modellerin hiç görmediği 372 görüntü / 468 plaka; ayrıca kaynak sete göre alt kümeler.

| | YOLO26n | YOLO11n |
|---|---|---|
| Precision | 0,954 | **0,973** |
| Recall | **0,940** | 0,930 |
| F1 | 0,947 | 0,951 |
| mAP50 | 0,980 | 0,981 |
| mAP50-95 | **0,844** | 0,838 |
| trplaka mAP50-95 (tam sahne, küçük plaka) | **0,837** | 0,823 |
| plakatanima mAP50-95 (640x640 esnetilmiş) | 0,856 | 0,857 |

- **[Ölçüm]** Doğruluk pratikte eşdeğer (farklar 1-2 puan; 372 görüntüde rastlantı olabilir). Yönü tutarlı: YOLO11n daha az yanlış alarm (precision), YOLO26n daha az kaçırma (recall) ve daha sıkı kutu (mAP50-95).
- **[Ölçüm]** Tek tek görüntü süresi (ms, ön işleme + çıkarım + son işleme):

| | GPU toplam | GPU çıkarım | CPU toplam | CPU çıkarım | Son işleme GPU / CPU |
|---|---|---|---|---|---|
| YOLO26n | 3,46 | 2,73 | **28,4** | 27,5 | 0,43 / 0,37 |
| YOLO11n | **3,07** | 2,35 | 31,8 | 30,7 | 0,42 / 0,38 |

- **[Ölçüm]** GPU'da YOLO11n, CPU'da YOLO26n daha hızlı. YOLO26n'in hesabı %16 daha az (5,4'e karşı 6,4 GFLOPs) ama katmanı daha fazla (fused 121'e karşı 101). Bu boyuttaki modellerde GPU süresini katman başına başlatılan işlem sayısı, CPU süresini hesap miktarı belirliyor.
- **[Ölçüm]** İkisi de gerçek zamanlının çok üstünde: GPU'da ~300, CPU'da ~35 görüntü/sn.
- **[Ölçüm]** Seçim: sistemde **YOLO26n** kullanılacak. Gerekçe: tespitten sonra OCR geldiği için kaçırılan plaka kayıp kayıttır (recall önemli); yanlış alarm OCR ve plaka kurallarında elenir; sıkı kutu OCR'a temiz kırpma verir; GPU'suz bilgisayarda da daha hızlı.

## 4. YOLO26 ve YOLO11 farkı

- **[Kaynak + Ölçüm]** NMS'siz uçtan uca çıkarım: YOLO26 çift başlıklı (dual-head) tasarım kullanıyor; eğitimde iki başlık birlikte eğitiliyor, çıkarımda sadece "her nesneye tek tahmin" veren başlık çalışıyor [1].
  Bizim gözlemimiz: eğitimde YOLO26 epoch'u ~42 sn ve 4,8 GB VRAM; YOLO11 ~37 sn ve 4,2 GB. İki başlığı birlikte eğitmenin maliyetiyle tutarlı.
- **[Ölçüm]** NMS'siz yapının hız avantajı **görülmedi**: son işleme süresi hem toplu doğrulamada (0,3 ms) hem tek görüntüde GPU'da (0,43 / 0,42 ms) hem CPU'da (0,37 / 0,38 ms) iki modelde aynı. Neden: görüntü başına 1-2 plaka varken NMS'nin eleyecek pek bir şeyi yok. YOLO26n'in CPU'daki üstünlüğü NMS'den değil, daha az hesaptan geliyor. NMS'siz yapının kazancı kalabalık sahnelerde (çok nesne) beklenir.
- **[Kaynak + Ölçüm]** DFL kaldırıldı: kutu koordinatları daha basit ve donanım dostu biçimde tahmin ediliyor; export ve quantization kolaylaşıyor [1][2]. Bizim loglarımızda YOLO26'da `l1_loss`, YOLO11'de `dfl_loss` sütunu var.
- **[Kaynak + Ölçüm]** MuSGD optimizer, kararlı yakınsama için [1][3]. Ultralytics YOLO26 için MuSGD'yi kendiliğinden seçti (eğitim logu); YOLO26n'in daha erken yakınsaması bununla tutarlı (tek başına kanıt değil: mimari de farklı).
- **[Kaynak + Ölçüm]** STAL (küçük nesneye duyarlı etiket atama): küçük nesneler için pozitif örnek kapsamını garanti ediyor [1]. Küçük plakalı tam sahnelerde (trplaka) YOLO26n'in mAP50-95 üstünlüğü büyüyor (+1,4 puan); bu STAL ile **tutarlı** ama aynı alt kümede mAP50'de YOLO11n önde, yani eğilim, kanıt değil.

## 5. OCR'a köprü

- **[Ölçüm]** Veri setindeki bir araçta plakanın üstünde isim yazılı bir çerçeve var. YOLO yalnızca plaka kutusunu kırptığı için OCR bu yazıyı görmeyecek: "neden önce YOLO, sonra OCR?" sorusunun somut cevabı.
- **[Ölçüm]** Turkish Number Plates'te yabancı (ör. Hindistan formatı) plakalar var: tespit eğitimi için faydalı, ama OCR testinde kullanılmayacak.

## 6. OCR test seti (doğru cevaplar)

- **[Ölçüm]** tr-plaka-recognition'ın test bölmesindeki plakalar elle etiketlendi: 166 fotoğraf, 250 plaka. **231 okunabilir, 19 okunamaz** (insan da okuyamadı; OCR puanına girmez, sayısı raporlanır).
- **[Ölçüm]** Neden test bölmesi: aynı etiketler hem OCR'ı tek başına (etiket kutusundan kırpılan plaka) hem tüm hattı (YOLO26n'in bulduğu kutu) ölçmeye yarıyor. YOLO bu fotoğrafları eğitimde hiç görmedi.
- **[Ölçüm]** Neden tam çözünürlük: eğitim seti 640 piksele küçültülmüştü. OCR her pikseli istediği için kırpmalar `raw/` içindeki orijinal fotoğraftan yapılıyor (etiketler normalize olduğu için her çözünürlüğe uyuyor).
- **[Ölçüm]** Plaka genişliği (tam çözünürlük, 250 plaka): medyan 159 px; 60 px altı 3, 60-100 px 49, 100-150 px 68, 150-250 px 68, 250 px üstü 62. OCR sonuçları bu gruplara göre de raporlanacak ("OCR hangi boyutta zorlanıyor?").
- **[Ölçüm]** Yanlılık önlemi: metinler sıfırdan yazıldı, OCR çıktısıyla ön doldurulmadı. İnsan önüne konan öneriyi onaylamaya meyillidir; ön dolduran motor kayırılmış olurdu.
- **[Ölçüm]** Yazım hatası önlemi: etiketleme aracı her yanıtı Türk plaka biçimine göre anında denetledi; biçime uymayan yanıt ancak ikinci onayla kaydedildi.
- **[Ölçüm]** Araç Tkinter ile yazıldı: denediğimiz OpenCV 5.1.0 penceresi Türkçe klavyedeki "İ" tuşunu "0" olarak okudu, etiketlere fark edilmeden yanlış karakter girerdi.
- **[Ölçüm]** Gizlilik: plaka metinleri (`ocr/data/`) public repoya konmadı; teslim paketine girecek.

---

## Kaynaklar

1. Jocher ve ark., *Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models*, arXiv:2606.03748 (2026). https://arxiv.org/abs/2606.03748
2. *Ultralytics YOLO Evolution: An Overview of YOLO26, YOLO11, YOLOv8, and YOLOv5*, arXiv:2510.09653. https://arxiv.org/abs/2510.09653
3. *YOLO26: Key Architectural Enhancements and Performance Benchmarking for Real-Time Object Detection*, arXiv:2509.25164. https://arxiv.org/abs/2509.25164
