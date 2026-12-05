-- Akıllı Otopark: MySQL 8 schema. Safe to run again (IF NOT EXISTS / INSERT IGNORE).
--     sudo mysql < database/schema.sql
-- The application connects with its own user (see README); this file only creates the tables.

SET NAMES utf8mb4;   -- the Turkish car park name and the view are stored correctly whatever the client locale

CREATE DATABASE IF NOT EXISTS akilli_otopark CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE akilli_otopark;

-- The car park itself: capacity and tariff (one row)
CREATE TABLE IF NOT EXISTS otopark_durumu (
    id INT PRIMARY KEY DEFAULT 1,
    otopark_adi VARCHAR(100) NOT NULL,
    toplam_kapasite INT NOT NULL,
    mevcut_doluluk INT NOT NULL DEFAULT 0,
    saatlik_ucret DECIMAL(6,2) NOT NULL DEFAULT 10.00,          -- per started hour
    son_guncelleme TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
);
INSERT IGNORE INTO otopark_durumu (id, otopark_adi, toplam_kapasite, mevcut_doluluk, saatlik_ucret)
VALUES (1, 'Atatürk Üniversitesi Merkez Otopark', 100, 0, 10.00);

-- Every plate read at a gate: the model's output and the manual review queue
CREATE TABLE IF NOT EXISTS tespitler (
    id INT AUTO_INCREMENT PRIMARY KEY,
    zaman DATETIME(3) NOT NULL,
    kaynak VARCHAR(255) NOT NULL,                                -- photo / camera
    kapi ENUM('GIRIS', 'CIKIS') NULL,                            -- gate; NULL = decided from the records
    x1 INT NOT NULL, y1 INT NOT NULL, x2 INT NOT NULL, y2 INT NOT NULL,
    yolo_guven DECIMAL(4,3) NOT NULL,
    ocr_ham VARCHAR(20) NOT NULL,                                -- OCR output before the plate rules
    plaka VARCHAR(15) NULL,                                      -- valid plate after the rules, no spaces
    ocr_guven DECIMAL(4,3) NOT NULL,
    durum ENUM('OK', 'ONAY_BEKLIYOR', 'ONAYLANDI', 'REDDEDILDI') NOT NULL,
    onaylanan_plaka VARCHAR(15) NULL,                            -- plate typed by the attendant
    INDEX idx_tespit_durum (durum),
    INDEX idx_tespit_plaka (plaka)
);

-- Parking records: entry, exit, fee; each record points to the readings that opened and closed it
CREATE TABLE IF NOT EXISTS arac_kayitlari (
    id INT AUTO_INCREMENT PRIMARY KEY,
    plaka VARCHAR(15) NOT NULL,
    giris_saati DATETIME NOT NULL,
    cikis_saati DATETIME NULL,
    ucret DECIMAL(8,2) NULL,                                     -- set at exit
    durum ENUM('ICERIDE', 'CIKIS_YAPTI') NOT NULL DEFAULT 'ICERIDE',
    giris_tespit_id INT NULL,
    cikis_tespit_id INT NULL,
    INDEX idx_plaka_durum (plaka, durum),
    CONSTRAINT fk_kayit_giris FOREIGN KEY (giris_tespit_id) REFERENCES tespitler(id),
    CONSTRAINT fk_kayit_cikis FOREIGN KEY (cikis_tespit_id) REFERENCES tespitler(id)
);

-- The system's own occupancy history (after every entry and exit)
CREATE TABLE IF NOT EXISTS doluluk_loglari (
    id INT AUTO_INCREMENT PRIMARY KEY,
    kayit_zamani DATETIME NOT NULL,
    doluluk_sayisi INT NOT NULL,
    doluluk_orani DECIMAL(5,2) NOT NULL
);

-- Raw time-series data (UCI Parking Birmingham); the forecasting models read it from here
CREATE TABLE IF NOT EXISTS doluluk_verisi (
    id INT AUTO_INCREMENT PRIMARY KEY,
    otopark_kodu VARCHAR(50) NOT NULL,
    kapasite INT NOT NULL,
    doluluk INT NOT NULL,
    zaman DATETIME NOT NULL,
    UNIQUE KEY uq_doluluk (otopark_kodu, zaman)
);

-- Forecasts of the time-series models, in vehicles, with the actual value
CREATE TABLE IF NOT EXISTS doluluk_tahminleri (
    id INT AUTO_INCREMENT PRIMARY KEY,
    otopark_kodu VARCHAR(50) NOT NULL,
    model_adi VARCHAR(50) NOT NULL,
    hedef_zaman DATETIME NOT NULL,
    tahmin DOUBLE NOT NULL,
    gercek DOUBLE NULL,
    olusturma_zamani DATETIME NOT NULL,
    INDEX idx_tahmin (otopark_kodu, model_adi, hedef_zaman)
);

-- Scores of every model (detection, OCR, end to end, real world, forecast)
CREATE TABLE IF NOT EXISTS model_metrikleri (
    id INT AUTO_INCREMENT PRIMARY KEY,
    gorev VARCHAR(20) NOT NULL,
    model_adi VARCHAR(50) NOT NULL,
    metrik VARCHAR(50) NOT NULL,
    deger DOUBLE NOT NULL,
    veri_bolumu VARCHAR(10) NOT NULL,
    calisma_zamani DATETIME NOT NULL,
    UNIQUE KEY uq_metrik (gorev, model_adi, metrik, veri_bolumu, calisma_zamani)
);

-- Current occupancy is counted from the open records, not from a counter that could drift
CREATE OR REPLACE VIEW anlik_doluluk AS
SELECT o.id AS otopark_id, o.otopark_adi, o.toplam_kapasite,
       COUNT(k.id) AS iceride,
       o.toplam_kapasite - COUNT(k.id) AS bos_yer,
       ROUND(100 * COUNT(k.id) / o.toplam_kapasite, 2) AS doluluk_orani
FROM otopark_durumu o
LEFT JOIN arac_kayitlari k ON k.durum = 'ICERIDE'
GROUP BY o.id, o.otopark_adi, o.toplam_kapasite;
