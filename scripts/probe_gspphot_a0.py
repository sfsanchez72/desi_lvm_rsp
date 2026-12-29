import os
import numpy as np, pyarrow.parquet as pq
from astropy.io import fits
from astropy.coordinates import SkyCoord
import astropy.units as u
t = pq.read_table('data/interim/desi_dr1_quality_selected_d41.parquet', columns=['MWSALL_ROW','REGIME','TARGET_RA','TARGET_DEC','FINAL_TEFF','FINAL_LOGG']).to_pydict()
rows = np.array(t['MWSALL_ROW']); reg = np.array(t['REGIME'])
with fits.open(os.environ.get("DESI_MWSALL", "data/raw/mwsall-pix-iron.fits"), memmap=True) as h:
    G = h['GAIA'].data
    a0 = np.asarray(G['AZERO_GSPPHOT'])[rows].astype(float); plx = np.asarray(G['PARALLAX'])[rows].astype(float)
    poe = np.asarray(G['PARALLAX_OVER_ERROR'])[rows].astype(float)
    ebv = np.asarray(h['GAIA'].data['EBPMINRP_GSPPHOT'])[rows].astype(float)
cols = [c for c in fits.getheader(os.environ.get("DESI_MWSALL", "data/raw/mwsall-pix-iron.fits"), 'GAIA') if False]
d = np.where(poe > 5, 1000/plx, np.nan)
b = np.abs(SkyCoord(np.array(t['TARGET_RA'])*u.deg, np.array(t['TARGET_DEC'])*u.deg).galactic.b.deg)
T = np.array(t['FINAL_TEFF']); g=np.array(t['FINAL_LOGG'])
cool = (reg=='cool') & np.isfinite(a0) & np.isfinite(d)
print('cool stars: median GSP-Phot A0 by distance and |b|')
for lo,hi in ((0,100),(100,200),(200,400),(400,800),(800,1600),(1600,5000)):
    line=[]
    for bl,bh in ((0,10),(10,30),(30,50),(50,90)):
        m=cool&(d>=lo)&(d<hi)&(b>=bl)&(b<bh)
        line.append(f"|b|{bl}-{bh}: n{m.sum():6d} med {np.median(a0[m]) if m.sum() else np.nan:.3f}")
    print(f"d {lo:4d}-{hi:4d}  "+"  ".join(line))
m=cool&(d<200)&(b>30)
print('nearby high-|b| cool: A0 p10/50/90', np.percentile(a0[m],[10,50,90]).round(3),' Teff median',np.median(T[m]).round(0),' logg',np.median(g[m]).round(2))
print('\ncool stars at |b|>50: median A0 by Teff (rows) and distance (cols)')
for tl,th in ((3000,3500),(3500,4000),(4000,4500),(4500,5000),(5000,6000),(6000,7000),(7000,10000)):
    line=[]
    for lo,hi in ((0,200),(200,800),(800,2000),(2000,8000)):
        m=cool&(b>50)&(T>=tl)&(T<th)&(d>=lo)&(d<hi)
        line.append(f"{lo}-{hi}pc n{m.sum():6d} {np.median(a0[m]) if m.sum()>=20 else np.nan:.3f}")
    allm=(reg=='cool')&(T>=tl)&(T<th)
    print(f"Teff {tl}-{th}: "+"  ".join(line)+f"   | all cool candidates in Teff bin: {allm.sum()}")
