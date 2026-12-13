"""Download and parse the NHC ATCF archive (a-decks and b-decks), North Atlantic and East Pacific.

Used as a long test bed for the recalibration methods of core/recal_archive.py: twenty seasons of
operational intensity forecasts with their best tracks, where the AIFS record has eighteen months.

Output: data/atcf_archive/<year>/{a,b}{al,ep}NNYYYY.dat.gz   (raw files, as served)
        data/atcf_archive/forecasts.csv   atcf_id, init, tech, lead, lat, lon, vmax_kt
        data/atcf_archive/best.csv        atcf_id, time, lat, lon, vmax_kt, pmin_hpa, stage

Run from the repo root:  python pipeline/fetch_nhc_archive.py [first_year last_year]   (default 2005 2024)
"""
import gzip, os, re, sys, time, urllib.request
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/data/atcf_archive"
URL = "https://ftp.nhc.noaa.gov/atcf/archive"
# statistical-dynamical and dynamical intensity guidance, the consensus and the official forecast
TECHS = {"OFCL", "OFCI", "DSHP", "SHIP", "LGEM", "SHF5", "OCD5", "IVCN", "ICON", "HWFI", "HWRF", "GHMI", "GFDL",
         "GFSI", "AVNI", "AVNO", "EMXI", "HMNI", "HFAI", "HFBI", "CARQ"}
LEADS = set(range(0, 169, 6))

def get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl"}), timeout=120) as r:
                return r.read()
        except Exception as e:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))

def download(y0, y1):
    for year in range(y0, y1 + 1):
        os.makedirs(f"{OUT}/{year}", exist_ok=True)
        names = sorted(set(re.findall(r'href="([ab](?:al|ep)\d{6}\.dat\.gz)"', get(f"{URL}/{year}/").decode())))
        names = [n for n in names if int(n[3:5]) < 50]          # numbers 50 and above are tests and invests
        new = 0
        for n in names:
            f = f"{OUT}/{year}/{n}"
            if not os.path.exists(f):
                data = get(f"{URL}/{year}/{n}")
                with open(f + ".part", "wb") as h:
                    h.write(data)
                os.replace(f + ".part", f); new += 1
        print(f"{year}: {len(names)} files ({new} new)", flush=True)

def latlon(s):
    s = s.strip()
    if len(s) < 2 or s[-1] not in "NSEW":
        return np.nan
    v = float(s[:-1]) / 10.0
    return -v if s[-1] in "SW" else v

def parse():
    fc, bt = [], []
    for year in sorted(os.listdir(OUT)):
        if not year.isdigit():
            continue
        for n in sorted(os.listdir(f"{OUT}/{year}")):
            if not n.endswith(".dat.gz"):
                continue
            sid = n[1:9].upper()
            with gzip.open(f"{OUT}/{year}/{n}", "rt", errors="ignore") as h:
                for line in h:
                    p = [x.strip() for x in line.split(",")]
                    if len(p) < 11:
                        continue
                    try:
                        v = float(p[8])
                    except ValueError:
                        continue
                    if v <= 0:
                        continue
                    if n[0] == "b" and p[4] == "BEST":
                        try:
                            pm = float(p[9])
                        except ValueError:
                            pm = np.nan
                        bt.append((sid, p[2][:10], latlon(p[6]), latlon(p[7]), v, pm if pm > 0 else np.nan, p[10]))
                    elif n[0] == "a" and p[4] in TECHS:
                        try:
                            lead = int(p[5])
                        except ValueError:
                            continue
                        if lead in LEADS:
                            fc.append((sid, p[2][:10], p[4], lead, latlon(p[6]), latlon(p[7]), v))
    b = pd.DataFrame(bt, columns=["atcf_id", "time", "lat", "lon", "vmax_kt", "pmin_hpa", "stage"])
    b = b.drop_duplicates(["atcf_id", "time"])                 # one row per time (b-decks repeat per wind radius)
    f = pd.DataFrame(fc, columns=["atcf_id", "init", "tech", "lead", "lat", "lon", "vmax_kt"])
    f = f.drop_duplicates(["atcf_id", "init", "tech", "lead"])
    b.to_csv(f"{OUT}/best.csv", index=False); f.to_csv(f"{OUT}/forecasts.csv", index=False)
    print(f"best track: {len(b)} rows, {b.atcf_id.nunique()} storms; forecasts: {len(f)} rows, {f.atcf_id.nunique()} storms")
    print(f.groupby("tech").size().sort_values(ascending=False).to_string())

if __name__ == "__main__":
    y0, y1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (2005, 2024)
    download(y0, y1)
    parse()
