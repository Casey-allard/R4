import re, sys
def entries(p):
    s=open(p).read()
    parts=re.split(r'(?=\.visible \.entry )',s)
    d={}
    for x in parts[1:]:
        name=re.match(r'\.visible \.entry (\w+)',x).group(1)
        x='\n'.join(re.sub(r'__local_depot\d+','__local_depot',re.sub(r'\$L__BB\d+_','$L__BB_',l)) for l in x.splitlines() if l.strip() and not l.strip().startswith('.loc') and not l.strip().startswith('//'))
        d[name]=x
    return d
a=entries(sys.argv[1]); b=entries(sys.argv[2])
print('existing kernels with different code:', [n for n in a if a[n]!=b.get(n)] or 'none', '| existing:', len(a), '| new:', [n for n in b if n not in a])
