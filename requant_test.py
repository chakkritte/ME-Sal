"""Re-quantize the 16-bit test maps of gen_test.py (--bits 16) to fewer levels, stored as 16-bit PNG, with a floor of 1 level.

Validation check (runs/salicon_test/valdiag, MIT-style KL): float 0.1888, 8-bit 0.2360, 10-bit 0.1910, 12-bit 0.1892.
Example: python requant_test.py --src runs/salicon_test/mesal16/maps --bits 12 --out_dir runs/salicon_test/mesal12
"""
import argparse, hashlib, json, os, zipfile
from multiprocessing import Pool
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('--src', required=True)
ap.add_argument('--bits', type=int, required=True, choices=[10, 11, 12, 13, 14])
ap.add_argument('--out_dir', required=True)
a = ap.parse_args()
L, S = 2 ** a.bits - 1, 2 ** (16 - a.bits)
md = os.path.join(a.out_dir, 'maps'); os.makedirs(md, exist_ok=True)
names = sorted(f for f in os.listdir(a.src) if f.endswith('.png'))


def one(n):
    p = np.array(Image.open(os.path.join(a.src, n))).astype(np.float64) / 65535
    q = np.maximum(np.round(p * L), 1).astype(np.uint16) * S
    Image.fromarray(q).save(os.path.join(md, n), optimize=True)


with Pool(8) as pool:
    pool.map(one, names, chunksize=50)
zp = os.path.join(a.out_dir, 'submission.zip')
with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
    for n in names:
        z.write(os.path.join(md, n), arcname=n)
h = hashlib.sha256(open(zp, 'rb').read()).hexdigest()
json.dump({'src': os.path.abspath(a.src), 'bits': a.bits, 'floor': '1 level', 'n_maps': len(names), 'zip': os.path.abspath(zp),
           'zip_bytes': os.path.getsize(zp), 'zip_sha256': h}, open(os.path.join(a.out_dir, 'manifest.json'), 'w'), indent=1)
print('wrote', zp, os.path.getsize(zp))
