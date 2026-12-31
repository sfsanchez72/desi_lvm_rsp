"""D-61: version 60 against version 57 and the corrected MaStar, 15 exposures (report 40). Argument: obs (observed templates, default) or mod (model templates). In the files the arm "obs" is version 60 and "mod" is version 57."""
import sys,json,io,contextlib,numpy as np
from pathlib import Path
sys.path[:0]=["scripts","reports/evidence/probes"]; K=(sys.argv[1:] or ["obs"])[0]; sys.argv=["x","60"]
import run_mastar_test as t, mastar_controlled as m
R=Path("reports/40_lvm_d60"); R.mkdir(exist_ok=True); T=t.ROOT.parent/f"lvm_d60{K}_compare"; T.mkdir(exist_ok=True)
for a,b in(("mastar","mastar2"),("obs",K+"60"),("mod",K+"57")):   # third arm: version 57, same kind of templates
    if not (T/a).is_symlink(): (T/a).symlink_to(t.ROOT/"out"/b)
m.ROOT,m.OUT=T,R
with contextlib.redirect_stdout(io.StringIO()): m.main()
(R/"29_per_exposure.json").rename(R/f"{K}_vs_d57_per_exposure.json"); (R/"29_summary.json").rename(R/f"{K}_vs_d57_summary.json")
D=json.load(open(R/f"{K}_vs_d57_per_exposure.json")); S=json.load(open(R/f"{K}_vs_d57_summary.json"))["arms"]; use=[e for e in D if "obs" in D[e]]; rng=np.random.default_rng(49); O={"N":sum(D[e]["n_spec"] for e in use)}
for lab,a in(("60",'obs'),("57",'mod')): O[lab+"-MaStar"]={"chi2":S[a]["chi2 ratio"],**{k:S[a][k+" diff"] for k in("Teff","Log_g","Fe","alpha","Av")},"win":[round(100*S[a][w][0],2) for w in("3700-4500","4500-5800","5800-7600","7600-9800")]}
def b(f):
    v=[f(e) for e in use]; g=lambda i:float(np.nanmedian(np.concatenate([v[k] for k in i]))); return [round(g(range(len(v))),4),round(float(np.std([g(rng.integers(0,len(v),len(v))) for _ in range(500)])),4),int(sum(np.nanmedian(x)>0 for x in v))]
A=lambda e,a,k:np.array(D[e][a][k],float)
O["60-57"]={k:b(lambda e:A(e,"obs",k)-A(e,"mod",k)) for k in("Teff","Log_g","Fe","alpha","Av")}; x=[A(e,"obs","chi2")/A(e,"mod","chi2") for e in use]; q=np.array([np.median(v) for v in x]); O["chi2 60/57"]={"all":float(np.median(np.concatenate(x))),"lower":int((np.concatenate(x)<1).sum()),"per exp":[float(np.median(q)),float(np.std([np.median(rng.choice(q,len(q))) for _ in range(1000)]))],"exp lower":int((q<1).sum())}
for k in("np_flux_Halpha","np_flux_Hbeta","np_flux_OIII"): O[k]=b(lambda e:100*(A(e,"obs",k)/A(e,"mod",k)-1))
json.dump(O,open(R/f"{K}_vs_d57.json","w"),indent=1); print(json.dumps(O))
