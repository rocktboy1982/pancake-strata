import json,sys,collections
for f in sys.argv[1:]:
    print("==",f)
    for line in open(f):
        r=json.loads(line)
        reg=r.get("regime",{})
        pp={}
        for row in r["rows"]:
            c=row["case"]
            if c in("short","edit"): continue
            pp[c]=(row["prompt"],row["prompt_tps"],row["decode_tps"])
        print(r["t"][11:16],r["arm"].ljust(16),"att",r["attempt"],"slow",reg.get("slow"),"pf1st",reg.get("prefill"),
              " ".join(f"{c}:{v[1]:.0f}/{v[2]:.0f}" for c,v in pp.items()))
