D='/home/dan/clone-of-d/pancake-box/leads-test'
for l in open(D+'/stages.txt'):
    if l.startswith(('cmp1|','stockmake|','stocksmoke|')): print(l.strip()[:900]); print()
print(open(D+'/stock_make.sh').read()[:2500])
