# Memperkecil ukuran model bila lebih dari batas GitHub (100 MB). Pemakaian: python compress_model.py models/babycry_system.joblib
import sys, os, joblib
p = sys.argv[1] if len(sys.argv) > 1 else "models/babycry_system.joblib"
before = os.path.getsize(p) / 1e6
B = joblib.load(p)
joblib.dump(B, p, compress=3)
print(f"Ukuran: {before:.1f} MB -> {os.path.getsize(p)/1e6:.1f} MB")
