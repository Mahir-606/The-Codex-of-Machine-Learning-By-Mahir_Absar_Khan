r"""Copy ch/*.tex to chb/ converting "straight quotes" to TeX curly quotes outside \code{...}."""
import re, os, glob
os.makedirs('chb', exist_ok=True)
def conv(text):
    out=[]; i=0
    # protect \code{...}, \texttt{...}, verbatim-like
    pat=re.compile(r'\\(code|texttt)\{')
    while True:
        m=pat.search(text,i)
        if not m:
            out.append(re.sub(r'"([^"\n]*?)"', r"``\1''", text[i:])); break
        out.append(re.sub(r'"([^"\n]*?)"', r"``\1''", text[i:m.start()]))
        # find matching brace
        j=m.end(); depth=1
        while depth:
            if text[j]=='{': depth+=1
            elif text[j]=='}': depth-=1
            j+=1
        out.append(text[m.start():j].replace('\\_', '\\_\\allowbreak{}')); i=j
    return ''.join(out)
for f in glob.glob('chapters/*.tex'):
    t = conv(open(f).read())
    t = re.sub(r'(\\section\{Project (\d+):[^\n]*)', lambda m: m.group(1) + '\\label{proj:' + m.group(2) + '}', t)
    def idx(m):
        x = m.group(1)
        plain = re.sub(r'\\[a-zA-Z]+\s*', '', x).replace('{', '').replace('}', '')
        plain = plain.replace('!', '"!').replace('@', '"@').replace('|', '"|')
        if x[:1].isupper() and not any(c.isupper() for c in x[1:]): x = x[0].lower() + x[1:]
        disp = x.replace('!', '"!').replace('@', '"@').replace('|', '"|')
        return '\\term{' + m.group(1) + '}\\index{' + plain.lower() + '@' + disp + '}'
    t = re.sub(r'\\term\{([^{}]*)\}', idx, t)
    def chidx(m):
        if m.group(2) in ('intro', 'math', 'cheat', 'chooser', 'gloss'): return m.group(0)
        title = m.group(1)
        plain = title.replace('\\&', 'and').replace('(', '').replace(')', '')
        return m.group(0) + '\\index{' + plain.lower() + '@' + title + '}'
    t = re.sub(r'\\chapter\{([^{}]*)\}\\label\{ch:([a-z]+)\}', chidx, t)
    open('chb/'+os.path.basename(f),'w').write(t)
