"""Compare regenerated Taxim outputs with the reference results bundled in the repo."""
import sys, os
import numpy as np
import cv2

out, ref, objs = sys.argv[1], sys.argv[2], sys.argv[3:]
ok = True
for obj in objs:
    for kind in ("sim", "shadow", "compose"):
        f = f"{obj}_{kind}.jpg"
        p, r = os.path.join(out, f), os.path.join(ref, f)
        if not os.path.exists(p):
            print(f"[compare] {f}: MISSING"); ok = False; continue
        a = cv2.imread(p).astype(float)
        msg = f"[compare] {f}: {a.shape[1]}x{a.shape[0]} mean={a.mean():.1f} std={a.std():.1f}"
        if os.path.exists(r):
            b = cv2.imread(r).astype(float)
            if a.shape == b.shape:
                mad = np.abs(a - b).mean()
                psnr = cv2.PSNR(a.astype(np.uint8), b.astype(np.uint8))
                msg += f" | vs reference: MAD={mad:.2f} PSNR={psnr:.1f} dB"
                if mad > 2.0: ok = False; msg += " (too different)"
        if a.std() < 1.0:
            ok = False; msg += " (blank image)"
        print(msg)
    f = f"{obj}_height.npy"
    p, r = os.path.join(out, f), os.path.join(ref, f)
    if not os.path.exists(p):
        print(f"[compare] {f}: MISSING"); ok = False; continue
    h = np.load(p)
    msg = f"[compare] {f}: shape={h.shape} range=[{h.min():.2f},{h.max():.2f}] px"
    if os.path.exists(r):
        hr = np.load(r)
        if hr.shape == h.shape:
            d = np.abs(h - hr)
            msg += f" | vs reference: max|diff|={d.max():.4f} mean|diff|={d.mean():.4f} px"
            if d.max() > 1.0: ok = False; msg += " (too different)"
    print(msg)
print("[compare] all outputs consistent with references" if ok else "[compare] MISMATCH")
sys.exit(0 if ok else 1)
