# Uji cepat: python selftest.py [path_model]
import sys, time
import numpy as np
import cry_engine as ce
path = sys.argv[1] if len(sys.argv) > 1 else "models/babycry_system.joblib"
B = ce.load_bundle(path)
print("Bundle dimuat. Kelas:", B["classes"], "| T =", round(B["T"], 3), "| metode unknown:", B["ood"]["method"], "| ambang:", round(B["ood"]["thr"], 3))
rs = np.random.RandomState(0); sr = 16000; t = np.arange(sr * 3) / sr
tests = {"derau acak": rs.randn(sr * 3) * 0.05, "nada 400 Hz": 0.3 * np.sin(2 * np.pi * 400 * t), "audio pendek 1 detik": rs.randn(sr) * 0.05, "audio 5 detik 22 kHz": rs.randn(22050 * 5) * 0.05}
for name, y in tests.items():
    s = 22050 if "22 kHz" in name else sr
    t0 = time.time(); r, y3 = ce.analyze_audio(B, y.astype(np.float32), s)
    print(f"[{name}] status={r['status']} | utama={r['primary']} ({100*r['confidence']:.0f}%) | urgensi={r['urgensi']} | multi={r['mixed']} | {time.time()-t0:.2f} dtk")
occ = ce.occlusion(B, y3, r["primary"]); dl = ce.deletion_test(B, y3, r["primary"], occ)
print("XAI occlusion OK | deletion test:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in dl.items()})
print("SELFTEST SELESAI TANPA ERROR")
