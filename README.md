# Aplikasi Streamlit: Analisis Tangisan Bayi (Kelompok 9 IS794-E)

Prototipe aplikasi inferensi sesuai rencana di laporan (Diagram 4 dan bagian Deployment). Pengguna mengunggah atau merekam suara, lalu aplikasi menampilkan penyebab tangisan beserta confidence terkalibrasi, status Unknown cry, indikasi multi-penyebab, urgensi, rekomendasi tindakan, dan penjelasan XAI.

Sistem ini alat bantu pemahaman, bukan alat diagnosis medis.

## 1. Isi paket

```
babycry_streamlit/
  app.py                  halaman Streamlit
  cry_engine.py           mesin inferensi (fitur, kalibrasi, Unknown cry, mixed cry, urgensi, solusi, XAI)
  selftest.py             uji cepat tanpa antarmuka
  compress_model.py       memperkecil model bila lebih dari 100 MB
  requirements.txt        library Python
  packages.txt            paket sistem (ffmpeg untuk mp3/m4a, libsndfile)
  .streamlit/config.toml  pengaturan Streamlit
  models/                 TARUH babycry_system.joblib DI SINI
```

Berkas model TIDAK ikut di dalam zip karena dihasilkan dari notebookmu sendiri.

## 2. Persiapan sebelum apa pun

### 2.1 Ambil berkas model
Setelah notebook KELOMPOK_9_SISTEM_LANJUTAN selesai, modelnya ada di:

    output_babycry_system/models/babycry_system.joblib

Salin ke folder models/ di paket ini (nama harus persis sama).

### 2.2 Samakan versi scikit-learn
Model disimpan dengan joblib sehingga versi scikit-learn saat memuat harus sama dengan saat training. Di lingkungan notebookmu cek:

    python -c "import sklearn, numpy; print(sklearn.__version__, numpy.__version__)"

Laporanmu mencatat scikit-learn 1.8.0 dan numpy 2.4.2. Bila hasilnya berbeda, ubah baris scikit-learn pada requirements.txt agar sama persis. Ketidaksamaan versi adalah penyebab error nomor satu saat deploy.

### 2.3 Cek ukuran model
    ls -lh models/babycry_system.joblib      (Windows: dir models)

- Di bawah 25 MB: boleh diunggah lewat browser GitHub.
- 25 sampai 100 MB: unggah lewat git (bagian 4), bukan lewat browser.
- Di atas 100 MB: jalankan `python compress_model.py` dahulu. Bila masih lebih dari 100 MB, kecilkan max_iter pada HGB atau jumlah campuran pada kepala multi-label di notebook lalu simpan ulang.

## 3. Uji di komputer sendiri

Pakai Python 3.12 atau 3.13 (Streamlit paling stabil di versi tersebut; boleh berbeda dari Python notebook asalkan versi scikit-learn sama).

    cd babycry_streamlit
    python -m venv .venv
    # Windows:  .venv\Scripts\activate        Mac/Linux:  source .venv/bin/activate
    pip install -r requirements.txt

Uji tanpa antarmuka dahulu:

    python selftest.py

Hasil yang diharapkan: bundle termuat, empat audio uji dianalisis, lalu tulisan SELFTEST SELESAI TANPA ERROR. Setelah itu jalankan aplikasi:

    streamlit run app.py

Buka alamat yang muncul (biasanya http://localhost:8501). Analisis pertama lebih lambat beberapa detik karena librosa mengompilasi fungsi pitch.

## 4. Deploy gratis ke Streamlit Community Cloud

### 4.1 Buat repository GitHub
1. Buat akun di github.com, lalu buat repository baru (Public lebih mudah; Private juga bisa dihubungkan).
2. Dari folder babycry_streamlit (pastikan models/babycry_system.joblib sudah ada), jalankan:

        git init
        git add .
        git commit -m "Aplikasi analisis tangisan bayi"
        git branch -M main
        git remote add origin https://github.com/USERNAME/NAMA-REPO.git
        git push -u origin main

   Ganti USERNAME dan NAMA-REPO. Bila diminta password, pakai Personal Access Token GitHub (Settings, Developer settings, Personal access tokens). Berkas lebih dari 100 MB ditolak GitHub; lihat 2.3.

Alternatif tanpa git (hanya bila model di bawah 25 MB): di halaman repository klik Add file, Upload files, seret seluruh isi folder (termasuk folder .streamlit dan models), lalu Commit.

### 4.2 Hubungkan ke Streamlit
1. Buka share.streamlit.io dan login dengan akun GitHub.
2. Klik Create app, pilih repository, branch main, dan Main file path: app.py.
3. Klik Advanced settings, pilih Python 3.12 atau 3.13.
4. Klik Deploy. Instalasi pertama memakan beberapa menit (librosa dan numba cukup besar). Setelah selesai kamu mendapat tautan seperti https://nama-app.streamlit.app yang bisa dibagikan.

### 4.3 Memperbarui model atau kode
Ganti berkas lalu:

    git add .
    git commit -m "Perbarui model"
    git push

Aplikasi akan memuat ulang otomatis.

## 5. Alternatif: Hugging Face Spaces
1. Buat Space baru di huggingface.co/spaces, pilih SDK Streamlit.
2. Unggah semua isi folder ini (git atau antarmuka web; berkas besar ditangani otomatis).
3. Pastikan requirements.txt dan packages.txt ikut. Space akan membangun dan menjalankan app.py.

## 6. Cara memakai aplikasi
1. Pilih Unggah file (wav, mp3, ogg, flac, m4a) atau Rekam suara (butuh izin mikrofon di browser; Streamlit 1.40 ke atas).
2. Aplikasi menganalisis jendela 3 detik dengan energi terbesar. Audio yang lebih pendek dipadding dengan pantulan sinyal, sama seperti saat training.
3. Baca status. Dikenali berarti sistem yakin pada salah satu kelas; Unknown cry berarti sistem menolak menebak; Bukan tangisan berarti audio bukan tangisan.
4. Centang Tampilkan penjelasan XAI untuk melihat segmen waktu yang paling memengaruhi keputusan, beserta uji deletion.

## 7. Kesesuaian dengan rencana laporan (Diagram 4)

| Langkah rencana | Di aplikasi |
|---|---|
| 1 Audio masuk (wav/mp3, durasi bebas) | Unggah atau rekam; format dibaca lewat soundfile, ffmpeg bila perlu |
| 2 Preprocessing (16 kHz, mono, potong atau pad 3 detik) | prepare_audio di cry_engine.py |
| 3 Embedding atau fitur | 101 fitur akustik (MFCC, delta, spektral, rasio pita, F0); embedding pretrained tidak dipakai |
| 4 Klasifikasi | HGB tuned |
| 5 Gerbang Unknown cry | Skor conf (terpilih lewat LOCO) dengan ambang dari validasi |
| 6 Probabilitas terkalibrasi dan confidence | Temperature scaling |
| 7 Deteksi multi-penyebab | Kepala multi-label (HGB per penyebab), eksperimen |
| 8 Skor urgensi | Aturan dengan bobot risiko usulan tim |
| 9 Rekomendasi tindakan | Basis pengetahuan aturan, draf |
| 10 Penjelasan XAI | Occlusion sensitivity per jendela waktu plus uji deletion (sesuai Tabel 20), bukan Grad-CAM |
| 11 Keluaran ke pengguna | Halaman hasil |

Yang belum ada: pengurangan derau opsional (dilewati karena training tidak memakainya) dan normalisasi amplitudo (sengaja dimatikan di preprocessing).

## 8. Masalah yang sering muncul

| Gejala | Penyebab dan solusi |
|---|---|
| InconsistentVersionWarning, atau error saat memuat model | Versi scikit-learn tidak sama dengan saat training. Samakan di requirements.txt (bagian 2.2). |
| ModuleNotFoundError numpy._core | Model disimpan dengan numpy 2.x tetapi lingkungan memakai numpy 1.x. Pastikan numpy>=2.0. |
| Berkas model belum ada | models/babycry_system.joblib belum disalin atau ikut terabaikan git. Cek `git ls-files models`. |
| mp3 atau m4a gagal dibaca | packages.txt (ffmpeg) tidak ikut terunggah, atau jalankan lokal tanpa ffmpeg terpasang. |
| Tombol rekam tidak ada | Streamlit lama. `pip install -U streamlit`. |
| Rekaman selalu Unknown cry atau hasil aneh | Perekaman mikrofon berbeda dari data latih (domain gap sumber, lihat bagian 8.8 laporan). Dekatkan mikrofon dan kurangi derau. Ini keterbatasan model, bukan bug. |
| Aplikasi tertidur | Streamlit Community Cloud menidurkan aplikasi yang lama tidak dikunjungi; buka tautannya lalu klik tombol bangunkan. |
| Out of memory di Cloud | Kecilkan model (compress_model.py atau kurangi max_iter) lalu deploy ulang. |

## 9. Catatan penting
- Audio diproses di memori dan tidak disimpan oleh aplikasi ini.
- Nilai urgensi dan teks saran masih draf tim, belum divalidasi tenaga kesehatan anak. Jangan dipakai untuk keputusan medis.
- Mixed cry hanya diuji pada audio sintetis dan Unknown cry lemah mendeteksi kelas baru (lihat bagian 8.14 dan 8.15 laporan).
- Skor sistem kemungkinan optimistis karena split belum berbasis rekaman (bagian 8.7 laporan).
