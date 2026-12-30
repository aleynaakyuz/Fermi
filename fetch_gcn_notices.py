"""
Fetch the public GCN notice page for every trigger in the study, from
https://gcn.gsfc.nasa.gov/other/<trigger number>.fermi. The trigger number is
int(TRIGTIME) from the trigdat header. One request at a time with a 0.5 s pause;
pages already fetched are skipped. About 2,000 pages, ~21 MB.

Output: data/gcn_notices/<trigger number>.fermi and data/gcn_notices/index.json
        {trigger: {num, file, http}}
"""
import glob
import json
import os
import subprocess
import time
from collections import Counter

from astropy.io import fits

D = "data/gcn_notices"
IDX = f"{D}/index.json"


def main():
    os.makedirs(D, exist_ok=True)
    trigs = sorted(os.path.basename(f)[:-5] for f in glob.glob("site/all/results/*.json"))
    idx = json.load(open(IDX)) if os.path.exists(IDX) else {}
    n_new = 0
    for i, b in enumerate(trigs, 1):
        if b in idx and idx[b].get("http") in ("200", "404"):
            continue
        f = sorted(glob.glob(f"data/gbm/{b}/glg_trigdat_all_*.fit"))
        if not f:
            idx[b] = {"num": None, "file": None, "http": "no trigdat"}
            continue
        num = int(fits.getheader(f[-1])["TRIGTIME"])
        path = f"{D}/{num}.fermi"
        code = subprocess.run(["curl", "-s", "-m", "30", "-o", path, "-w", "%{http_code}",
                               f"https://gcn.gsfc.nasa.gov/other/{num}.fermi"],
                              capture_output=True, text=True).stdout.strip()
        if code != "200" and os.path.exists(path):
            os.remove(path)
        idx[b] = {"num": num, "file": path if code == "200" else None, "http": code}
        n_new += 1
        if n_new % 50 == 0:
            json.dump(idx, open(IDX + ".tmp", "w"), indent=0)
            os.replace(IDX + ".tmp", IDX)
            print(f"{i}/{len(trigs)} fetched {n_new}", flush=True)
        time.sleep(0.5)
    json.dump(idx, open(IDX + ".tmp", "w"), indent=0)
    os.replace(IDX + ".tmp", IDX)
    print("done", Counter(v["http"] for v in idx.values()))


if __name__ == "__main__":
    main()
