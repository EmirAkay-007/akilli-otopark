import math
import sys
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Optional
import mysql.connector
from mysql.connector import Error

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ocr"))
from connection import settings  # noqa: E402  (.env'deki MYSQL_* ayarlarını okur)
from plate_rules import is_valid  # noqa: E402  (tek kural kaynağı ocr/plate_rules.py)

# PlateReader'ın durumu -> tespitler.durum
DURUM = {"ok": "OK", "review": "ONAY_BEKLIYOR"}


def get_db_config() -> dict:
    """Bağlantı ayarları repo kökündeki .env'den (MYSQL_HOST, MYSQL_PORT, MYSQL_USER, MYSQL_PASSWORD,
    MYSQL_DATABASE); database/connection.py ile aynı kaynak, şifre koda yazılmaz."""
    s = settings()
    return {
        "host": s["MYSQL_HOST"],
        "port": int(s["MYSQL_PORT"]),
        "user": s["MYSQL_USER"],
        "password": s["MYSQL_PASSWORD"],
        "database": s["MYSQL_DATABASE"],
    }

class ParkingDatabase:
    def __init__(self, config: Optional[dict] = None):
        self.config = config or get_db_config()

    def _get_connection(self):
        return mysql.connector.connect(**self.config)

    def get_occupancy_status(self) -> dict:
        """Sayac yerine doğrudan anlik_doluluk view'ından gerçek doluluğu getirme:"""
        conn = self._get_connection()
        cursor = conn.cursor(dictionary=True)
        try:
            cursor.execute("SELECT * FROM anlik_doluluk WHERE otopark_id = 1")
            return cursor.fetchone() or {}
        finally:
            cursor.close()
            conn.close()

    def log_detection(self, kaynak: str, bbox: tuple, yolo_guven: float, ocr_ham: str,
                      plaka: Optional[str], ocr_guven: float, kapi: Optional[str] = None,
                      status: Optional[str] = None, conf_threshold: float = 0.7) -> int:
        """Kameranın gördüğü her plakayı tespitler tablosuna ve gerekirse onay kuyruğuna yazma.

        status: PlateReader'ın verdiği "ok" / "review"; verilirse karar ondan alınır (kural tek yerde
        kalsın diye). Verilmezse eski davranış: geçerli plaka ve ocr_guven >= conf_threshold.
        0.7, ocr/engines.py'deki MIN_CONF ile aynı (doğrulama setinde seçildi).
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        now = datetime.now()
        x1, y1, x2, y2 = (int(round(v)) for v in bbox)  # PlateReader kutuları float döndürür
        clean_plaka = plaka.replace(" ", "") if plaka else None
        if status is not None:
            durum = DURUM[status]
        else:
            durum = "OK" if (clean_plaka and ocr_guven >= conf_threshold) else "ONAY_BEKLIYOR"
        ocr_ham = (ocr_ham or "")[:20]  # sütun varchar(20)

        try:
            cursor.execute(
                """INSERT INTO tespitler 
                   (zaman, kaynak, kapi, x1, y1, x2, y2, yolo_guven, ocr_ham, plaka, ocr_guven, durum)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (now, kaynak, kapi, x1, y1, x2, y2, float(yolo_guven), ocr_ham, clean_plaka, float(ocr_guven), durum)
            )
            conn.commit()
            return cursor.lastrowid
        finally:
            cursor.close()
            conn.close()

    def process_plate(self, plaka: str, kapi: Optional[str] = None,
                      tespit_id: Optional[int] = None, cooldown_minutes: float = 0.3,
                      zaman: Optional[datetime] = None) -> dict:
        """Plakayı boşluksuz işler. kapi ('GIRIS'/'CIKIS') verilirse kapı bazlı kontrol yapar ve
        verilmezse içerideki duruma göre otomatik giriş/çıkış uygular.
        zaman: aracın kapıdan geçtiği an; verilmezse şimdi. Onay kuyruğundan gelen plakada tespitin
        zamanı verilir, yoksa giriş saati (ve ücret) görevlinin onayladığı ana kayardı.
        """
        plaka = plaka.replace(" ", "").upper()
        conn = self._get_connection()
        cursor = conn.cursor(dictionary=True)
        now = zaman or datetime.now()

        try:
            cursor.execute(
                "SELECT id, giris_saati FROM arac_kayitlari WHERE plaka = %s AND durum = 'ICERIDE' ORDER BY id DESC LIMIT 1",
                (plaka,)
            )
            active_record = cursor.fetchone()

            #Kapı parametresi verilmişse hatalı yönlendirmeleri yakala
            if kapi == "GIRIS" and active_record is not None:
                return {"islem": "UYARI", "mesaj": f"{plaka} zaten içeride görünüyor (Aynı kayıtın tekrar girilmesi durumunda giriş)."}
            if kapi == "CIKIS" and active_record is None:
                return {"islem": "UYARI", "mesaj": f"{plaka} için içeride aktif giriş kaydı bulunamadı (Kayıtsız çıkış)."}

            #GİRİŞ İŞLEMİ
            if active_record is None:
                cursor.execute(
                    "SELECT cikis_saati FROM arac_kayitlari WHERE plaka = %s AND durum = 'CIKIS_YAPTI' ORDER BY id DESC LIMIT 1",
                    (plaka,)
                )
                last_exit = cursor.fetchone()
                if last_exit and last_exit["cikis_saati"] and (now - last_exit["cikis_saati"]) < timedelta(minutes=cooldown_minutes):
                    return {"islem": "YOKSAYILDI", "mesaj": f"{plaka} az önce çıkış yaptı (çift okuma koruması)."}

                cursor.execute(
                    "INSERT INTO arac_kayitlari (plaka, giris_saati, durum, giris_tespit_id) VALUES (%s, %s, 'ICERIDE', %s)",
                    (plaka, now, tespit_id)
                )
                conn.commit()
                self._sync_and_log_occupancy(cursor, conn, now)
                return {"islem": "GIRIS", "plaka": plaka, "zaman": now.strftime("%Y-%m-%d %H:%M:%S")}

            #ÇIKIŞ İŞLEMİ (Başlayan her saat üzerinden ücret hesaplanır)
            else:
                if (now - active_record["giris_saati"]) < timedelta(minutes=cooldown_minutes):
                    return {"islem": "YOKSAYILDI", "mesaj": f"{plaka} az önce giriş yaptı (çift okuma koruması)."}

                cursor.execute("SELECT saatlik_ucret FROM otopark_durumu WHERE id = 1")
                tarife_row = cursor.fetchone()
                saatlik_ucret = float(tarife_row["saatlik_ucret"]) if tarife_row else 10.0

                sure_saniye = max(1, (now - active_record["giris_saati"]).total_seconds())
                baslayan_saat = math.ceil(sure_saniye / 3600)
                ucret = round(baslayan_saat * saatlik_ucret, 2)

                cursor.execute(
                    """UPDATE arac_kayitlari 
                       SET cikis_saati = %s, ucret = %s, durum = 'CIKIS_YAPTI', cikis_tespit_id = %s 
                       WHERE id = %s""",
                    (now, ucret, tespit_id, active_record["id"])
                )
                conn.commit()
                self._sync_and_log_occupancy(cursor, conn, now)
                return {
                    "islem": "CIKIS",
                    "plaka": plaka,
                    "zaman": now.strftime("%Y-%m-%d %H:%M:%S"),
                    "sure_saat": baslayan_saat,
                    "ucret": ucret
                }

        except Error as e:
            conn.rollback()
            return {"islem": "HATA", "mesaj": str(e)}
        finally:
            cursor.close()
            conn.close()

    def _sync_and_log_occupancy(self, cursor, conn, timestamp: datetime):
        """anlik_doluluk view'ından güncel sayıyı alıp doluluk_loglari ve otopark_durumu'nu güncelleme:"""
        cursor.execute("SELECT iceride, doluluk_orani FROM anlik_doluluk WHERE otopark_id = 1")
        row = cursor.fetchone()
        if row:
            cursor.execute("UPDATE otopark_durumu SET mevcut_doluluk = %s WHERE id = 1", (row["iceride"],))
            cursor.execute(
                "INSERT INTO doluluk_loglari (kayit_zamani, doluluk_sayisi, doluluk_orani) VALUES (%s, %s, %s)",
                (timestamp, row["iceride"], row["doluluk_orani"])
            )
            conn.commit()

    # Onay kuyruğu: durumu ONAY_BEKLIYOR olan tespitler

    def list_pending(self, limit: int = 50) -> list:
        """Görevlinin bakacağı tespitler, eskiden yeniye."""
        return self.fetch_table(
            """SELECT id, zaman, kaynak, kapi, yolo_guven, ocr_ham, plaka, ocr_guven
               FROM tespitler WHERE durum = 'ONAY_BEKLIYOR' ORDER BY id LIMIT %s""", (limit,))

    def approve(self, tespit_id: int, plaka: str) -> dict:
        """Görevli plakayı onaylar (gerekirse düzeltir): tespit ONAYLANDI olur, sonra giriş/çıkış işlenir.

        Önce durum değiştirilir ve yalnızca ONAY_BEKLIYOR satır güncellenir: aynı tespit iki kez
        onaylanırsa (çift tıklama) ikinci seferde güncellenecek satır kalmaz, kayıt iki kez açılmaz.
        Giriş/çıkış tespitin zamanıyla işlenir, onaylanan andan değil.
        """
        plaka = plaka.replace(" ", "").upper()
        if not is_valid(plaka):
            return {"islem": "HATA", "mesaj": f"{plaka} geçerli bir Türk plakası değil."}
        conn = self._get_connection()
        cursor = conn.cursor(dictionary=True)
        try:
            cursor.execute(
                """UPDATE tespitler SET durum = 'ONAYLANDI', onaylanan_plaka = %s
                   WHERE id = %s AND durum = 'ONAY_BEKLIYOR'""",
                (plaka, tespit_id)
            )
            if cursor.rowcount != 1:
                conn.rollback()
                return {"islem": "HATA", "mesaj": f"Tespit #{tespit_id} onay beklemiyor (zaten işlenmiş)."}
            cursor.execute("SELECT kapi, zaman FROM tespitler WHERE id = %s", (tespit_id,))
            tespit = cursor.fetchone()
            conn.commit()
        finally:
            cursor.close()
            conn.close()
        return self.process_plate(plaka, kapi=tespit["kapi"], tespit_id=tespit_id, zaman=tespit["zaman"])

    def reject(self, tespit_id: int) -> bool:
        """Görevli okumayı reddeder (plaka değil ya da okunamıyor): kayıt açılmaz."""
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute(
                "UPDATE tespitler SET durum = 'REDDEDILDI' WHERE id = %s AND durum = 'ONAY_BEKLIYOR'",
                (tespit_id,)
            )
            conn.commit()
            return cursor.rowcount == 1
        finally:
            cursor.close()
            conn.close()

    def fetch_table(self, sql: str, params: Optional[tuple] = None) -> list:
        """SELECT sonucu sözlük listesi olarak; DECIMAL sütunlar float'a çevrilir (pandas ve grafikler için)."""
        conn = self._get_connection()
        cursor = conn.cursor(dictionary=True)
        try:
            cursor.execute(sql, params)
            return [{k: float(v) if isinstance(v, Decimal) else v for k, v in row.items()}
                    for row in cursor.fetchall()]
        finally:
            cursor.close()
            conn.close()

    def save_model_metric(self, gorev: str, model_adi: str, metrik: str, deger: float, veri_bolumu: str = "test"):
        """Tüm modellerin (YOLO, OCR, Forecast) metriklerini model_metrikleri tablosuna yazma"""
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute(
                """INSERT INTO model_metrikleri (gorev, model_adi, metrik, deger, veri_bolumu, calisma_zamani)
                   VALUES (%s, %s, %s, %s, %s, %s)""",
                (gorev, model_adi, metrik, float(deger), veri_bolumu, datetime.now())
            )
            conn.commit()
        finally:
            cursor.close()
            conn.close()

    def save_forecast_predictions(self, otopark_kodu: str, model_adi: str, records: list):
        """Zaman serisi tahminlerini doluluk_tahminleri tablosuna toplu kaydeder."""
        conn = self._get_connection()
        cursor = conn.cursor()
        now = datetime.now()
        try:
            sql = """INSERT INTO doluluk_tahminleri 
                     (otopark_kodu, model_adi, hedef_zaman, tahmin, gercek, olusturma_zamani)
                     VALUES (%s, %s, %s, %s, %s, %s)"""
            data = [(otopark_kodu, model_adi, r["hedef_zaman"], float(r["tahmin"]),
                     float(r["gercek"]) if r.get("gercek") is not None else None, now) for r in records]
            cursor.executemany(sql, data)
            conn.commit()
        finally:
            cursor.close()
            conn.close()
