import re, sys, datetime, collections
LOG="/home/dan/clone-of-d/pancake-box/leads-test/run.log"
pat=re.compile(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (START|END|FAIL|INTERRUPT)\s*(\S*)')
ev=[]
for l in open(LOG,errors='replace'):
    m=pat.match(l)
    if m: ev.append((datetime.datetime.strptime(m.group(1),'%Y-%m-%d %H:%M:%S'),m.group(2),m.group(3)))
# stages: pair START with next END/FAIL of same name
st=[]; open_={}
for t,k,n in ev:
    if k=='START': open_[n]=t
    elif k in('END','FAIL') and n in open_:
        st.append((open_.pop(n),t,n,k)); 
st.sort()
def window(since):
    s=[x for x in st if x[0]>=since]
    if not s: return None
    span=(s[-1][1]-s[0][0]).total_seconds()
    busy=sum((e-b).total_seconds() for b,e,_,_ in s)
    gaps=[(s[i+1][0]-s[i][1]).total_seconds() for i in range(len(s)-1)]
    fail=[x for x in s if x[3]=='FAIL']
    failt=sum((e-b).total_seconds() for b,e,_,_ in fail)
    tiny=[x for x in s if (x[1]-x[0]).total_seconds()<60]
    return dict(n=len(s),span_h=span/3600,busy_h=busy/3600,gap_h=sum(gaps)/3600,gap_n=len(gaps),gap_avg_s=(sum(gaps)/len(gaps) if gaps else 0),gap_max_m=max(gaps)/60 if gaps else 0,fail_n=len(fail),fail_h=failt/3600,tiny_n=len(tiny))
now=st[-1][1]
for label,since in (("since 2026-12-05 00:00",datetime.datetime(2026,12,5,0,0)),("since 2026-12-04 00:00",datetime.datetime(2026,12,4,0,0)),("last 7 days",now-datetime.timedelta(days=7))):
    print(label, window(since))
print("--- longest stages since 12-04 (min):")
for b,e,n,k in sorted([x for x in st if x[0]>=datetime.datetime(2026,12,4)],key=lambda x:-(x[1]-x[0]).total_seconds())[:14]:
    print("  %-22s %-4s %6.1f min  %s"%(n,k,(e-b).total_seconds()/60,b.strftime('%m-%d %H:%M')))
print("--- gaps > 5 min since 12-04 (idle between stages):")
s=[x for x in st if x[0]>=datetime.datetime(2026,12,4)]
for i in range(len(s)-1):
    g=(s[i+1][0]-s[i][1]).total_seconds()/60
    if g>5: print("  after %-20s gap %6.1f min  (%s)"%(s[i][2],g,s[i][1].strftime('%m-%d %H:%M')))
print("--- failed stages since 12-04 with duration:")
for b,e,n,k in s:
    if k=='FAIL': print("  %-22s %6.1f min"%(n,(e-b).total_seconds()/60))
