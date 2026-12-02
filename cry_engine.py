# Mesin inferensi sistem tangisan bayi (HGB tuned + confidence terkalibrasi + Unknown cry + Mixed cry + urgensi + solusi + XAI).
# Fungsi fitur dan analisis disalin dari notebook KELOMPOK_9_SISTEM_LANJUTAN agar hasilnya sama dengan saat training.
import io, os, tempfile, itertools
import numpy as np
import joblib
from scipy.fft import dct
from scipy.special import softmax
import librosa
import soundfile as sf

# ---------- konfigurasi (HARUS sama dengan notebook) ----------
TARGET_SR = 16000
N_SAMPLES = 48000
N_FFT, HOP, N_MELS, N_MFCC = 1024, 256, 64, 20
ENABLE_F0 = True
LEVELS = ["Low", "Medium", "High"]
FREQS = np.linspace(0, TARGET_SR / 2, N_FFT // 2 + 1)
MEL_FB = librosa.filters.mel(sr=TARGET_SR, n_fft=N_FFT, n_mels=N_MELS, fmin=20.0, fmax=8000.0)
BANDS = [(0, 500), (500, 2000), (2000, 4000), (4000, 8001)]


def _ms(name, v):
    return {f"{name}_mean": float(np.mean(v)), f"{name}_std": float(np.std(v))}


def extract_features(y):
    y = np.nan_to_num(y.astype(np.float32))
    if len(y) < N_FFT: y = np.pad(y, (0, N_FFT - len(y)))
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) ** 2
    L = 10 * np.log10(np.maximum(MEL_FB @ S, 1e-10)); L = np.maximum(L, L.max() - 80.0)
    mfcc = dct(L, axis=0, norm="ortho")[:N_MFCC]
    delta = np.gradient(mfcc, axis=1) if mfcc.shape[1] > 1 else np.zeros_like(mfcc)
    f = {}
    for i in range(N_MFCC): f.update(_ms(f"mfcc{i+1:02d}", mfcc[i]))
    for i in range(N_MFCC): f.update(_ms(f"dmfcc{i+1:02d}", delta[i]))
    tot = S.sum(0) + 1e-12
    cen = (FREQS[:, None] * S).sum(0) / tot
    bw = np.sqrt((S * (FREQS[:, None] - cen[None, :]) ** 2).sum(0) / tot)
    cum = np.cumsum(S, axis=0); roll = FREQS[np.argmax(cum >= 0.85 * cum[-1:], axis=0)]
    flat = np.exp(np.mean(np.log(S[1:] + 1e-12), axis=0)) / (np.mean(S[1:] + 1e-12, axis=0))
    fr = np.lib.stride_tricks.sliding_window_view(y, N_FFT)[::HOP]
    zcr = np.mean(np.diff(np.signbit(fr).astype(np.int8), axis=1) != 0, axis=1)
    rms = 20 * np.log10(np.sqrt(np.mean(fr.astype(np.float64) ** 2, axis=1)) + 1e-6)
    flux = np.sqrt((np.diff(L, axis=1) ** 2).sum(0)) if L.shape[1] > 1 else np.zeros(1)
    for nm, v in (("centroid", cen), ("bandwidth", bw), ("rolloff85", roll), ("flatness", flat), ("zcr", zcr), ("rms_db", rms), ("flux", flux)): f.update(_ms(nm, v))
    ms = S.mean(1); tms = ms.sum() + 1e-12
    for lo, hi in BANDS: f[f"bandratio_{lo}_{min(hi, 8000)}"] = float(ms[(FREQS >= lo) & (FREQS < hi)].sum() / tms)
    if ENABLE_F0:
        try:
            f0 = np.asarray(librosa.yin(y, fmin=150, fmax=1000, sr=TARGET_SR, frame_length=1024, hop_length=HOP))
            T_ = min(len(f0), S.shape[1]); act = S.sum(0)[:T_] > S.sum(0).max() * 1e-3; f0a = f0[:T_][act]
            f.update(f0_median=float(np.median(f0a)) if f0a.size else np.nan, f0_std=float(np.std(f0a)) if f0a.size else np.nan, voiced_ratio=float(act.mean()))
        except Exception:
            f.update(f0_median=np.nan, f0_std=np.nan, voiced_ratio=np.nan)
    return f


def logmel(y3):
    # log-Mel (dB) untuk visualisasi; sama dengan yang dipakai untuk MFCC
    S = np.abs(librosa.stft(y3.astype(np.float32), n_fft=N_FFT, hop_length=HOP)) ** 2
    L = 10 * np.log10(np.maximum(MEL_FB @ S, 1e-10)); return np.maximum(L, L.max() - 80.0)


# ---------- komponen sistem ----------
def apply_temperature(proba, T):
    return softmax(np.log(np.clip(proba, 1e-12, 1.0)) / T, axis=1)


def maha_score(M, X):
    P = M["pca"].transform(M["sc"].transform(M["imp"].transform(X)))
    d2 = np.stack([np.einsum("ij,jk,ik->i", P - mu, M["prec"], P - mu) for mu in M["means"]])
    return np.sqrt(np.maximum(d2.min(0), 0.0))


def ecdf(ref, s): return np.searchsorted(ref, s, side="right") / len(ref)


def ood_score(method, conf_s, maha_s, ref_conf, ref_maha):
    if method == "conf": return ecdf(ref_conf, conf_s)
    if method == "maha": return ecdf(ref_maha, maha_s)
    return 0.5 * (ecdf(ref_conf, conf_s) + ecdf(ref_maha, maha_s))


def hitung_urgensi(B, status, pc, conf, involved):
    if status == "Bukan tangisan": return "Tidak berlaku", 0.0, ["Audio bukan tangisan."]
    w = B["risk_weight"]; t1, t2 = B["urg_thresh"]; alasan = []
    score = float(sum(pc[c] * w.get(c, 0.0) for c in pc))
    if len(involved) >= 2:
        wm = 0.8 * max(w.get(c, 0.0) for c in involved)
        if wm > score: score = wm; alasan.append("Multi-penyebab: skor dinaikkan mengikuti penyebab terberat.")
    lvl = 0 if score < t1 else (1 if score < t2 else 2)
    if status == "Unknown cry" and lvl < 1: lvl = 1; alasan.append("Unknown cry: dinaikkan ke Medium karena sistem tidak yakin.")
    if status == "Dikenali" and conf < B["conf_low"] and lvl < 1: lvl = 1; alasan.append("Confidence rendah: dinaikkan ke Medium.")
    if not alasan: alasan.append("Berdasarkan skor risiko dari probabilitas dan bobot penyebab.")
    return LEVELS[lvl], score, alasan


def buat_rekomendasi(B, status, primary, involved, urg):
    kb = B["kb"]
    out = {"prioritas": kb["prioritas"][urg if urg in kb["prioritas"] else "Medium"], "langkah": [], "tanda_bahaya": kb["tanda_bahaya"], "pengasuh": kb["pengasuh"], "disclaimer": kb["disclaimer"]}
    if status == "Bukan tangisan": out["langkah"].append(("Saran", kb["non_target"])); out["tanda_bahaya"] = []; out["pengasuh"] = ""
    elif status == "Unknown cry": out["langkah"].append(("Saran umum", kb["unknown"]))
    else:
        cs = involved if len(involved) >= 2 else [primary]
        for c in cs: out["langkah"].append((f"Bila penyebabnya {B['names'][c].lower()}", kb["cause"][c]))
    return out


def analyze_batch(B, X):
    X = np.asarray(X, dtype=np.float32); cl = B["classes"]
    Pc = apply_temperature(B["model"].predict_proba(X), B["T"]); d = maha_score(B["maha"], X); o = B["ood"]
    s = ood_score(o["method"], 1 - Pc.max(1), d, o["ref_conf"], o["ref_maha"]); Pm = B["mix_head"].predict_proba(X); res = []
    for i in range(len(X)):
        pc = {c: float(Pc[i, j]) for j, c in enumerate(cl)}; j = int(Pc[i].argmax()); prim = cl[j]; conf = float(Pc[i, j])
        status = "Unknown cry" if s[i] > o["thr"] else ("Bukan tangisan" if prim == "Non_target" else "Dikenali")
        pm = {c: float(Pm[i, k]) for k, c in enumerate(B["causes"])}
        involved = [c for c in sorted(pm, key=pm.get, reverse=True) if pm[c] >= B["tau_mix"]] if status == "Dikenali" else []
        mixed = len(involved) >= 2
        urg, score, alasan = hitung_urgensi(B, status, pc, conf, involved if mixed else [])
        res.append({"status": status, "primary": prim, "confidence": conf, "probs": pc, "ood_skor": float(s[i]), "ood_ambang": float(o["thr"]), "mixed": mixed,
                    "involved": involved if mixed else [], "mix_probs": pm, "urgensi": urg, "urgensi_skor": score, "alasan_urgensi": alasan,
                    "rekomendasi": buat_rekomendasi(B, status, prim, involved if mixed else [], urg)})
    return res


# ---------- preprocessing audio (sama dengan notebook PREPROCESSING) ----------
def prepare_audio(y, sr):
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1: y = y.mean(axis=1)
    if sr != TARGET_SR: y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)
    if len(y) < 100: raise ValueError("Audio terlalu pendek atau kosong.")
    info = {"durasi_asli": len(y) / TARGET_SR, "mulai_dtk": 0.0, "dipadding": False}
    if len(y) > N_SAMPLES:   # ambil jendela 3 detik dengan energi terbesar
        e = np.concatenate([[0], np.cumsum(y.astype(np.float64) ** 2)]); win = e[N_SAMPLES:] - e[:-N_SAMPLES]
        st = int(np.argmax(win)); y = y[st:st + N_SAMPLES]; info["mulai_dtk"] = st / TARGET_SR
    elif len(y) < N_SAMPLES:
        info["dipadding"] = True
        while len(y) < N_SAMPLES: y = np.concatenate([y, y[::-1]])   # padding pantulan, bukan nol
    return y[:N_SAMPLES].astype(np.float32), info


def feature_vector(B, y3):
    f = extract_features(y3); return np.array([[f[k] for k in B["feature_names"]]], dtype=np.float32)


def analyze_audio(B, y, sr):
    y3, info = prepare_audio(y, sr)
    r = analyze_batch(B, feature_vector(B, y3))[0]; r["info_audio"] = info
    return r, y3


# ---------- XAI: occlusion sensitivity per jendela waktu + deletion test ----------
def _prob_class(B, ys, cls):
    ci = B["classes"].index(cls)
    X = np.vstack([feature_vector(B, y) for y in ys])
    return apply_temperature(B["model"].predict_proba(X), B["T"])[:, ci]


def occlusion(B, y3, cls, win_s=0.5, hop_s=0.25):
    w, h = int(win_s * TARGET_SR), int(hop_s * TARGET_SR)
    starts = list(range(0, N_SAMPLES - w + 1, h)); ys = [y3]
    for s in starts:
        z = y3.copy(); z[s:s + w] = 0.0; ys.append(z)      # jendela dibisukan
    p = _prob_class(B, ys, cls); base = float(p[0]); drops = base - p[1:]
    t = np.linspace(0, N_SAMPLES / TARGET_SR, 300); acc = np.zeros(300); cnt = np.zeros(300)
    for s, d in zip(starts, drops):
        m = (t >= s / TARGET_SR) & (t < (s + w) / TARGET_SR); acc[m] += d; cnt[m] += 1
    imp = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0.0)
    return {"base": base, "starts": np.array(starts) / TARGET_SR, "win": win_s, "drops": drops, "t": t, "imp": imp, "kelas": cls}


def deletion_test(B, y3, cls, occ, n_seg=6, k=2):
    # hapus k segmen terpenting vs semua kombinasi k segmen acak; penjelasan dianggap sahih bila penurunan segmen penting lebih besar
    seg = N_SAMPLES // n_seg; t, imp = occ["t"], occ["imp"]
    seg_imp = [float(imp[(t >= i * seg / TARGET_SR) & (t < (i + 1) * seg / TARGET_SR)].mean()) for i in range(n_seg)]
    top = tuple(sorted(np.argsort(seg_imp)[::-1][:k])); combos = list(itertools.combinations(range(n_seg), k)); ys = []
    for c in combos:
        z = y3.copy()
        for i in c: z[i * seg:(i + 1) * seg] = 0.0
        ys.append(z)
    p = _prob_class(B, ys, cls); drops = occ["base"] - p
    d_top = float(drops[combos.index(top)]); d_rand = float(np.mean(drops))
    return {"drop_top": d_top, "drop_random": d_rand, "sahih": bool(d_top > d_rand), "k": k, "n_seg": n_seg, "segmen_top": [int(i) for i in top]}


# ---------- IO ----------
def load_bundle(path):
    B = joblib.load(path)
    need = {"classes", "causes", "model", "T", "maha", "ood", "mix_head", "tau_mix", "risk_weight", "urg_thresh", "conf_low", "kb", "names", "feature_names"}
    miss = need - set(B)
    if miss: raise ValueError(f"Bundle tidak lengkap, kunci hilang: {sorted(miss)}")
    return B


def load_audio_bytes(data, filename="audio.wav"):
    try:
        y, sr = sf.read(io.BytesIO(data), dtype="float32")
        if y.ndim > 1: y = y.mean(axis=1)
        return y, sr
    except Exception:
        suffix = os.path.splitext(filename)[1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data); path = tmp.name
        try:
            y, sr = librosa.load(path, sr=None, mono=True)   # mp3, m4a, dll via ffmpeg/audioread
            return y.astype(np.float32), sr
        finally:
            try: os.remove(path)
            except OSError: pass
