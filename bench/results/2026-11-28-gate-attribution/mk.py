import json,sys,os
D="/home/dan/auto-runs/gate-attrib-2026-11-27"
G="/home/dan/auto-runs/benchsweep/final-gate2"
s=json.load(open(G+"/plain-upstream.json")); e=json.load(open(G+"/updated-exact.json"))
ENV=e["env"]
def grp(name):
    k=list(ENV)
    P={
     "expdec":lambda x:x in("STRATA_EXPDEC","STRATA_EXPDEC_DOWN"),
     "attn":lambda x:"ATTN" in x and x!="STRATA_PROMPT_ATTN_IMMA" or x=="STRATA_QSA_ROWS",
     "gdn":lambda x:"GDN" in x or x=="STRATA_FUSE_CONVAB",
     "grrdna":lambda x:x.startswith(("STRATA_GR_","STRATA_RDNA","STRATA_HIPBLASLT","STRATA_NO_MULTI_GR")) or x=="STRATA_GR_RDNA",
     "prefill":lambda x:x.startswith(("STRATA_PF_","STRATA_PREFILL","STRATA_PROMPT_ATTN","STRATA_HIP_WMMA")),
    }
    if name=="all": return {x:ENV[x] for x in k}
    if name=="rest":
        used=set()
        for p in P.values(): used|={x for x in k if p(x)}
        return {x:ENV[x] for x in k if x not in used}
    if name.startswith("flag:"):
        return {x:ENV[x] for x in name[5:].split("+")}
    return {x:ENV[x] for x in k if P[name](x)}
def mk(name,envgroups,placement,profile,swaps=None,pcie=None,aff=None):
    c=json.loads(json.dumps(s)); c["exe"]=e["exe"]; c["env"]={}
    for g in envgroups: c["env"].update(grp(g))
    a=list(s["args"])
    pf={"stock":D+"/profile-stock.bin","pancake":D+"/profile-pancake.bin"}[profile]
    a[a.index("--expert-profile")+1]=pf
    if swaps: a+=["--adapt-swaps","32"]
    if aff: a+=["--pool-affinity","measure"]
    if pcie: a+=["--pcie-frac","0"]
    c["args"]=a
    json.dump(c,open(f"{D}/{name}.json","w"),indent=1)
    print(name,sorted(c["env"]),a[a.index("--expert-profile"):][:2],a[-6:])
if __name__=="__main__":
    n=sys.argv[1]; r=sys.argv[2]; envs=[x for x in sys.argv[3].split(",") if x]; prof=sys.argv[4]; plc=sys.argv[5] if len(sys.argv)>5 else ""
    mk(n,envs,0,prof,"swaps" in plc,"pcie" in plc,"aff" in plc)
