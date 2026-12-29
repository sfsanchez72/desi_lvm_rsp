import os
import sys, numpy as np, pyarrow.parquet as pq
sys.path.insert(0, "src")
from desi_lvm_rsp import dust
from astropy.io import fits
from sklearn.neighbors import BallTree
t = pq.read_table('data/interim/desi_dr1_quality_selected_d41.parquet', columns=['MWSALL_ROW','REGIME','TARGET_RA','TARGET_DEC','FINAL_TEFF']).to_pydict()
rows = np.array(t['MWSALL_ROW']); reg = np.array(t['REGIME']); T=np.array(t['FINAL_TEFF'])
with fits.open(os.environ.get("DESI_MWSALL", "data/raw/mwsall-pix-iron.fits"), memmap=True) as h:
    G = h['GAIA'].data
    a0 = np.asarray(G['AZERO_GSPPHOT'])[rows].astype(float); plx = np.asarray(G['PARALLAX'])[rows].astype(float)
    poe = np.asarray(G['PARALLAX_OVER_ERROR'])[rows].astype(float)
ra, dec = np.array(t['TARGET_RA']), np.array(t['TARGET_DEC'])
d = np.where(poe > 5, 1000/plx, np.nan)
ref = (reg=='cool') & (T>=5000) & (T<7000) & np.isfinite(a0) & np.isfinite(d)
print('reference (5000-7000 K)', ref.sum())
rng = np.random.default_rng(42); idx=np.flatnonzero(ref); test=rng.choice(idx,5000,replace=False); train=np.setdiff1d(idx,test)
tree = BallTree(np.radians(np.c_[dec[train], ra[train]]), metric="haversine")
p,s,n,r = dust.neighbour_a0(ra[test],dec[test],d[test],ra[train],dec[train],d[train],a0[train],tree=tree)
ok=np.isfinite(p); res=a0[test][ok]-p[ok]
print('held-out ref stars: predicted %.3f  resid med %.3f rsd %.3f  p16/84 %s' % (ok.mean(), np.median(res), 1.4826*np.median(np.abs(res-np.median(res))), np.percentile(res,[16,84]).round(3)))
for lo,hi in ((0,300),(300,1000),(1000,3000),(3000,1e9)):
    m=ok&(d[test]>=lo)&(d[test]<hi)
    if m.sum(): rr=a0[test][m]-p[m]; print(f'  d {lo}-{hi}: n {m.sum()} med {np.median(rr):.3f} rsd {1.4826*np.median(np.abs(rr-np.median(rr))):.3f}')
treeA = BallTree(np.radians(np.c_[dec[ref], ra[ref]]), metric="haversine")
def est(m):
    return dust.neighbour_a0(ra[m],dec[m],d[m],ra[ref],dec[ref],d[ref],a0[ref],tree=treeA)
hot=(reg!='cool')&~np.isfinite(a0)
p,s,n,r=est(hot)
for g in ('hot_rvs','hot_sp'):
    m=reg[hot]==g
    print(g,'no-A0',m.sum(),'with dist',np.isfinite(d[hot][m]).sum(),'estimated',np.isfinite(p[m]).sum(),'A0 p10/50/90',np.nanpercentile(p[m],[10,50,90]).round(3),'scatter med',np.nanmedian(s[m]).round(3))
    print('   unestimated with distance: d p50', np.nanmedian(d[hot][m][np.isnan(p[m])]).round(0) if np.isnan(p[m]).any() else None)
cm=(reg=='cool')&(T<4500)
sub=np.flatnonzero(cm); sub=rng.choice(sub, 5000, replace=False); mm=np.zeros(reg.size,bool); mm[sub]=True
p,s,n,r=est(mm)
ok=np.isfinite(p)
print('cool <4500 K sample 5000: has dist', np.isfinite(d[mm]).mean().round(3),' estimated', ok.mean().round(3), ' empirical A0 p10/50/90', np.nanpercentile(p,[10,50,90]).round(3), ' GSP-Phot A0 p10/50/90', np.nanpercentile(a0[mm],[10,50,90]).round(3))
