# Gesture & Vision Control App  
*(Hand Volume Control + Face Detection + Skin Tone Detector + Cup/Glass Object Detector)*

Aplikasi komputer vision berbasis **OpenCV** & **MediaPipe** untuk mengontrol volume dengan gesture tangan, deteksi wajah, deteksi kulit, serta deteksi objek gelas/cangkir.

File utama aplikasi: **hand_volume.py**

---

## 🟦 1. Persyaratan Sistem
- Windows 10/11  
- Python **3.11.x**  
- VS Code / PowerShell  
- Kamera laptop / USB  

---

## 🟩 2. Instalasi Python 3.11

```powershell
winget install --id Python.Python.3.11 -e
```

Cek versi:

```powershell
py -3.11 --version
```

---

## 🟧 3. Setup Project Folder

Buat folder proyek:

```
D:\Hand_Gesture
```

Simpan file program:

```
hand_volume.py
```

---

## 🟨 4. Membuat Virtual Environment (.venv)

```powershell
cd D:\Hand_Gesture
py -3.11 -m venv .venv
```

Aktifkan environment:

```powershell
.\.venv\Scriptsctivate
```

Prompt akan berubah menjadi:

```
(.venv) PS D:\Hand_Gesture>
```

---

## 🟥 5. Install Dependencies (VERSI KOMPATIBEL)

```powershell
python -m pip install --upgrade pip
pip install numpy==1.26.4
pip install opencv-python==4.9.0.80
pip install mediapipe==0.10.14
pip install pycaw==20240210
pip install comtypes==1.2.0
```

⚠️ **PENTING:**  
NumPy tidak boleh versi 2.x — OpenCV akan error.

---

## 🟦 6. Download Model Object Detector

Download model EfficientDet Lite0 dari MediaPipe:

🔗 https://storage.googleapis.com/mediapipe-assets/efficientdet_lite0.tflite

Buat folder:

```
D:\Hand_Gesture\models
```

Simpan file menjadi:

```
D:\Hand_Gesture\models\efficientdet_lite0.tflite
```

Pastikan path sesuai dengan script:

```python
MODEL_PATH = r"D:\Hand_Gesture\models\efficientdet_lite0.tflite"
```

---

## 🟩 7. Menjalankan Aplikasi

Pastikan kamu dalam `.venv`:

```powershell
cd D:\Hand_Gesture
.\.venv\Scriptsctivate
```

Jalankan program:

```powershell
python hand_volume.py
```

---

## 🟧 8. Kontrol Mode (Tekan di Jendela Kamera)

| Tombol | Mode |
|--------|------|
| **1** | Hand Volume Control |
| **2** | Face Detection |
| **3** | Skin Detector |
| **4** | Object Detector (cup / wine glass) |
| **Q** | Keluar |

**Catatan:** Tekan tombol di **jendela kamera OpenCV**, bukan di terminal.

---

## 🟨 9. Penjelasan Mode

### 🔵 Mode 1 — Hand Volume Control  
Mengontrol volume Windows berdasarkan jarak jempol–telunjuk.

### 🟢 Mode 2 — Face Detection  
Deteksi wajah menggunakan MediaPipe Face Detection.

### 🟡 Mode 3 — Skin Detector  
- Deteksi kulit HSV + YCrCb  
- Skin mask  
- Menentukan warna kulit  
- Label skin tone (Monk Skin Tone 2–10)  
- Rata-rata warna ditampilkan sebagai swatch  

### 🟣 Mode 4 — Object Detector  
- Deteksi objek **cup**, **wine glass**  
- Menampilkan bounding box  
- Confidence score  
- Counter objek  

---

## 🟥 10. Troubleshooting

### ❌ NumPy error “multiarray failed to import”
Gunakan hanya:

```powershell
pip install numpy==1.26.4
```

### ❌ Mode tidak berubah
- Fokuskan mouse ke jendela kamera  
- Tombol harus ditekan di jendela OpenCV  

### ❌ Kamera tidak terbuka
Gunakan:

```python
cv2.VideoCapture(0, cv2.CAP_DSHOW)
```

### ❌ Object Detector tidak bekerja
Pastikan:

```
D:\Hand_Gesture\models\efficientdet_lite0.tflite
```

---

## 🟦 11. Struktur Folder Final

```
D:\Hand_Gesture
│── hand_volume.py
│── README.md
│── .venv/
│── models/
│     └── efficientdet_lite0.tflite
```

---

## 🎉 12. Selesai!

Aplikasi selesai dan siap digunakan.  
Jika kamu ingin README versi GitHub, versi english, atau versi premium lengkap dengan screenshot & diagram — tinggal bilang saja!
