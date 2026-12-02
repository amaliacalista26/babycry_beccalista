import hashlib
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

import cry_engine as ce

st.set_page_config(page_title="Analisis Tangisan Bayi", page_icon="👶", layout="wide")
MODEL_PATH = Path(__file__).parent / "models" / "babycry_system.joblib"


# ------------------------------------------------------------------ pemuatan model
@st.cache_resource(show_spinner="Memuat model...")
def load_bundle_cached(path_str):
    return ce.load_bundle(path_str)


def get_bundle():
    if MODEL_PATH.exists():
        return load_bundle_cached(str(MODEL_PATH))
    st.error("Berkas model belum ada: models/babycry_system.joblib. Salin berkas itu dari folder output_babycry_system/models hasil notebook, lalu jalankan ulang aplikasi.")
    up = st.file_uploader("Atau unggah babycry_system.joblib untuk mencoba secara lokal", type=["joblib"])
    if up is None:
        st.stop()
    tmp = Path("/tmp") / "uploaded_babycry_system.joblib"
    tmp.write_bytes(up.getvalue())
    return load_bundle_cached(str(tmp))


# ------------------------------------------------------------------ analisis (di-cache per audio)
@st.cache_data(show_spinner=False, max_entries=20)
def run_analysis(data: bytes, name: str, _B):
    y, sr = ce.load_audio_bytes(data, name)
    r, y3 = ce.analyze_audio(_B, y, sr)
    return r, y3


@st.cache_data(show_spinner=False, max_entries=20)
def run_xai(data: bytes, name: str, cls: str, win_s: float, _B):
    y, sr = ce.load_audio_bytes(data, name)
    y3, _ = ce.prepare_audio(y, sr)
    occ = ce.occlusion(_B, y3, cls, win_s=win_s, hop_s=win_s / 2)
    dl = ce.deletion_test(_B, y3, cls, occ)
    return occ, dl, y3


# ------------------------------------------------------------------ tampilan
def plot_probs(B, r):
    names = B["names"]
    items = sorted(r["probs"].items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.barh([names[c].split(" (")[0] for c, _ in items], [100 * p for _, p in items], color="#4C72B0")
    for i, (_, p) in enumerate(items):
        ax.text(100 * p + 1, i, f"{100*p:.0f}%", va="center", fontsize=8)
    ax.set_xlim(0, 110); ax.set_xlabel("Probabilitas terkalibrasi (%)")
    fig.tight_layout(); return fig


def plot_waveform(y3):
    t = np.arange(len(y3)) / ce.TARGET_SR
    fig, ax = plt.subplots(figsize=(6, 1.8)); ax.plot(t, y3, lw=.5, color="#555"); ax.set_xlabel("Detik"); ax.set_ylabel("Amplitudo"); ax.set_xlim(0, t[-1])
    fig.tight_layout(); return fig


def plot_xai(y3, occ, dl, cls_name):
    L = ce.logmel(y3); dur = len(y3) / ce.TARGET_SR
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    a1.imshow(L, origin="lower", aspect="auto", extent=[0, dur, 0, L.shape[0]], cmap="magma")
    seg = dur / dl["n_seg"]
    for i in dl["segmen_top"]:
        a1.axvspan(i * seg, (i + 1) * seg, color="cyan", alpha=.25)
    a1.set_ylabel("Band Mel"); a1.set_title(f"Log-Mel spektrogram (area cyan = segmen yang paling berpengaruh untuk '{cls_name}')", fontsize=9)
    imp = occ["imp"]; t = occ["t"]
    a2.fill_between(t, imp, 0, where=imp >= 0, color="#55A868", alpha=.8, label="mendukung")
    a2.fill_between(t, imp, 0, where=imp < 0, color="#C44E52", alpha=.8, label="melemahkan")
    a2.axhline(0, color="k", lw=.6); a2.set_xlabel("Detik"); a2.set_ylabel("Penurunan probabilitas"); a2.legend(fontsize=8, loc="upper right")
    fig.tight_layout(); return fig


def show_result(B, r, y3):
    names = B["names"]
    st.subheader("Hasil analisis")
    if r["status"] == "Dikenali":
        st.success("Status: tangisan dikenali")
    elif r["status"] == "Unknown cry":
        st.warning("Status: Unknown cry. Pola suara tidak cocok dengan penyebab yang dikenal sistem, jadi sistem tidak menebak penyebabnya.")
    else:
        st.info("Status: audio terdeteksi bukan tangisan bayi.")

    info = r["info_audio"]
    if info["durasi_asli"] < 1.5:
        st.warning(f"Audio asli hanya {info['durasi_asli']:.1f} detik, hasil kurang andal. Rekam minimal 3 detik.")

    c1, c2 = st.columns([1.2, 1])
    with c1:
        if r["status"] == "Unknown cry":
            st.metric("Penyebab utama", "Tidak ditentukan")
        else:
            st.metric("Penyebab utama", names[r["primary"]].split(" (")[0])
            st.progress(min(max(r["confidence"], 0.0), 1.0), text=f"Confidence terkalibrasi: {100*r['confidence']:.1f}%")
        st.pyplot(plot_probs(B, r), clear_figure=True)
    with c2:
        u = r["urgensi"]
        label = f"Urgensi: {u} (skor {r['urgensi_skor']:.2f})"
        if u == "High": st.error(label)
        elif u == "Medium": st.warning(label)
        elif u == "Low": st.success(label)
        else: st.info("Urgensi: tidak berlaku")
        for a in r["alasan_urgensi"]: st.caption(a)
        if r["mixed"]:
            st.warning("Indikasi multi-penyebab (eksperimen): " + ", ".join(f"{names[c].split(' (')[0]} ({100*r['mix_probs'][c]:.0f}%)" for c in r["involved"]))
        else:
            st.caption("Tidak ada indikasi lebih dari satu penyebab. Deteksi multi-penyebab masih eksperimen dan hanya diuji pada audio sintetis.")
        st.caption(f"Jendela yang dianalisis: {info['mulai_dtk']:.1f} sampai {info['mulai_dtk']+3:.1f} detik dari rekaman {info['durasi_asli']:.1f} detik" + (" (dipadding karena pendek)" if info["dipadding"] else ""))
        st.pyplot(plot_waveform(y3), clear_figure=True)

    rk = r["rekomendasi"]
    st.subheader("Rekomendasi tindakan")
    st.write(rk["prioritas"])
    for judul, lst in rk["langkah"]:
        st.markdown(f"{judul}:")
        for i, t in enumerate(lst, 1):
            st.write(f"{i}. {t}")
    if rk["tanda_bahaya"]:
        with st.expander("Segera hubungi tenaga kesehatan bila ada tanda bahaya", expanded=(r["urgensi"] == "High")):
            for t in rk["tanda_bahaya"]: st.write("- " + t)
    if rk["pengasuh"]: st.info(rk["pengasuh"])
    st.caption(rk["disclaimer"])


# ------------------------------------------------------------------ halaman utama
B = get_bundle()
with st.sidebar:
    st.header("Tentang sistem")
    st.write("Klasifikasi alasan tangisan bayi berbasis suara dengan confidence score, deteksi Unknown cry, indikasi multi-penyebab, urgensi, rekomendasi tindakan, dan penjelasan XAI.")
    st.write("Kelompok 9 IS794-E, Universitas Multimedia Nusantara.")
    st.divider()
    st.caption("Parameter model")
    st.write(f"Temperature kalibrasi: {B['T']:.3f}")
    st.write(f"Metode Unknown cry: {B['ood']['method']} (ambang {B['ood']['thr']:.2f})")
    st.write(f"Ambang multi-penyebab: {B['tau_mix']:.2f}")
    st.write("Kelas: " + ", ".join(B["names"][c].split(" (")[0] for c in B["classes"]))
    st.divider()
    st.warning("Alat bantu pemahaman, bukan diagnosis medis. Aturan urgensi dan saran tindakan adalah draf yang belum divalidasi tenaga kesehatan anak.")

st.title("Analisis Tangisan Bayi")
st.write("Unggah rekaman atau rekam langsung suara tangisan bayi (minimal 3 detik, dekatkan perangkat ke bayi, kurangi suara latar).")

source = st.radio("Sumber audio", ["Unggah file", "Rekam suara"], horizontal=True)
data, name = None, "audio.wav"
if source == "Unggah file":
    up = st.file_uploader("Pilih file audio", type=["wav", "mp3", "ogg", "flac", "m4a"])
    if up is not None: data, name = up.getvalue(), up.name
else:
    if hasattr(st, "audio_input"):
        rec = st.audio_input("Tekan untuk merekam")
        if rec is not None: data, name = rec.getvalue(), "rekaman.wav"
    else:
        st.error("Versi Streamlit ini belum mendukung perekaman. Perbarui: pip install -U streamlit")

if data is None:
    st.info("Belum ada audio. Pilih salah satu sumber di atas.")
    st.stop()

st.audio(data)
digest = hashlib.md5(data).hexdigest()[:8]
try:
    with st.spinner("Menganalisis audio..."):
        r, y3 = run_analysis(data, name, B)
except Exception as e:
    st.error(f"Audio tidak dapat diproses: {e}")
    st.stop()

show_result(B, r, y3)

st.divider()
st.subheader("Penjelasan hasil (XAI)")
st.write("Penjelasan memakai occlusion sensitivity: tiap jendela waktu dibisukan bergantian, lalu dilihat seberapa turun probabilitas kelas yang diprediksi. Bagian yang bila dibisukan paling menurunkan probabilitas dianggap paling berpengaruh.")
if st.checkbox("Tampilkan penjelasan XAI", key=f"xai_{digest}"):
    win = st.select_slider("Lebar jendela (detik)", options=[0.25, 0.5, 0.75, 1.0], value=0.5)
    with st.spinner("Menghitung penjelasan..."):
        occ, dl, y3x = run_xai(data, name, r["primary"], win, B)
    nm = B["names"][r["primary"]].split(" (")[0]
    st.pyplot(plot_xai(y3x, occ, dl, nm), clear_figure=True)
    k = int(np.argmax(occ["drops"])); s0 = occ["starts"][k]
    if occ["drops"][k] > 0.01:
        st.write(f"Jendela yang paling berpengaruh untuk '{nm}' berada pada detik {s0:.2f} sampai {s0+occ['win']:.2f}: membisukannya menurunkan probabilitas sebesar {100*occ['drops'][k]:.1f} poin (dari {100*occ['base']:.1f}%).")
    else:
        st.write("Tidak ada satu jendela pun yang menonjol; keputusan tersebar di seluruh klip.")
    verdict = "penjelasan konsisten dengan perilaku model" if dl["sahih"] else "penjelasan belum meyakinkan (penghapusan segmen penting tidak lebih berdampak daripada segmen acak)"
    st.write(f"Uji deletion: menghapus {dl['k']} dari {dl['n_seg']} segmen yang dinilai terpenting menurunkan probabilitas {100*dl['drop_top']:.1f} poin, sedangkan menghapus {dl['k']} segmen acak rata-rata {100*dl['drop_random']:.1f} poin, jadi {verdict}.")
    st.caption("Catatan: importance mengukur ketergantungan model, bukan sebab-akibat pada bayi.")

with st.expander("Detail teknis"):
    st.write({"status": r["status"], "ood_skor": round(r["ood_skor"], 3), "ood_ambang": round(r["ood_ambang"], 3), "info_audio": r["info_audio"]})
    st.write({k: round(v, 4) for k, v in r["probs"].items()})
    st.write({k: round(v, 4) for k, v in r["mix_probs"].items()})
