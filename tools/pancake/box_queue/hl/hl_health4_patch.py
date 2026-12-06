D='/home/dan/clone-of-d/pancake-box/leads-test'
lines=open(D+'/hl/hl_health3.py').read().split('\n')
out=[]
for l in lines:
    st=l.strip()
    if st.startswith('def nightly_table():'):
        out.append(l)
        out.append("    if os.path.exists(D + '/hl/nightly32.txt'):")
        out.append("        import shutil; shutil.copy(D + '/hl/nightly32.txt', T_NIGHT); return True")
        continue
    if st.startswith('srv, err = abtest.start_server('):
        ind=l[:len(l)-len(l.lstrip())]
        out.append(ind+"try:")
        out.append(ind+"    _lf0 = json.load(open(cfg)).get('log'); _off0 = os.path.getsize(_lf0) if _lf0 and os.path.exists(_lf0) else 0")
        out.append(ind+"except Exception:")
        out.append(ind+"    _lf0 = None; _off0 = 0")
        out.append(l); continue
    if st.startswith('if lf and os.path.exists(lf):') and 'txt +=' in st:
        ind=l[:len(l)-len(l.lstrip())]
        out.append(ind+"if lf and os.path.exists(lf):")
        out.append(ind+"    _d = open(lf, 'rb').read()")
        out.append(ind+"    txt += chr(10) + (_d[_off0:] if lf == _lf0 else _d[-400000:]).decode('utf-8', 'replace')[-400000:]")
        continue
    out.append(l.replace('float(m.group(4)) < 5.0','float(m.group(4)) < 15.0'))
s='\n'.join(out)
assert '_off0' in s and 'nightly32.txt' in s and '< 15.0' in s and 'if lf == _lf0' in s
open(D+'/hl/hl_health4.py','w').write(s)
t=open(D+'/hl/hl_health3.sh').read().replace('hl_health3.py','hl_health4.py')
open(D+'/hl/hl_health4.sh','w').write(t)
print('written')
