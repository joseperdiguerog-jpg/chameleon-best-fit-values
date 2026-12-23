"""
Step 3a: download the public data into the folder data/ (run once).

  DESI DR2 BAO   13 measurements + covariance   (arXiv:2503.14738)
  DES-Dovekie    1820 supernovae + inverse covariance   (arXiv:2511.07517)
"""
import ssl
import urllib.request
from pathlib import Path

import certifi

DATA_DIR = Path(__file__).resolve().parent / "data"

BAO = "https://raw.githubusercontent.com/CobayaSampler/bao_data/master/desi_bao_dr2/"
DES = "https://raw.githubusercontent.com/des-science/DES-SN5YR/main/4_DISTANCES_COVMAT/"

FILES = {
    "desi_gaussian_bao_ALL_GCcomb_mean.txt": BAO,
    "desi_gaussian_bao_ALL_GCcomb_cov.txt": BAO,
    "DES-Dovekie_HD.csv": DES,
    "STAT+SYS.npz": DES,
}

if __name__ == "__main__":
    # python.org Python on macOS has no root certificates of its own, so we add
    # certifi's list. Certificate verification stays ON.
    context = ssl.create_default_context()
    context.load_verify_locations(certifi.where())

    DATA_DIR.mkdir(exist_ok=True)
    for name, base in FILES.items():
        path = DATA_DIR / name
        if path.exists():
            print(f"already there: {name}")
            continue
        url = base + name.replace("+", "%2B")
        with urllib.request.urlopen(url, context=context) as reply:
            content = reply.read()
        path.write_bytes(content)
        print(f"downloaded {name}  ({len(content) / 1e6:.2f} MB)")