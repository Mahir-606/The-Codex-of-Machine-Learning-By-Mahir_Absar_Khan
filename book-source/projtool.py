"""Turn an annotated project file into:
   code/<name>.py          clean runnable script (for readers)
   gen/<name>_code.tex     line-by-line code table (code | explanation)
   out/<name>.txt          captured printed output
   out/<name>_figN.pdf     figures produced by plt.show()
   gen/<name>_figs.tex     figure includes with captions

Annotated format:
   ##STEP Title of step          -> a dark header row in the table
   #%FIG caption                 -> caption for the next plt.show() figure (in order)
   code   #: explanation         -> one table row
"""
import sys, os, re, subprocess
from pygments.lexers import PythonLexer
from pygments.token import Token

ROOT = os.path.dirname(os.path.abspath(__file__))

def tex_escape(s):
    rep = {'\\': r'\textbackslash{}', '{': r'\{', '}': r'\}', '$': r'\$', '&': r'\&', '#': r'\#',
           '^': r'\textasciicircum{}', '_': r'\_', '%': r'\%', '~': r'\textasciitilde{}',
           '<': r'\textless{}', '>': r'\textgreater{}', '|': r'\textbar{}'}
    return ''.join(rep.get(c, c) for c in s)

def code_escape(s):
    out = tex_escape(s)
    out = out.replace("'", r"\textquotesingle{}").replace('"', r'\textquotedbl{}').replace('-', '-{}')
    out = out.replace(' ', r'\ ')
    for ch in ['(', ',', '[', '.', '=']:
        out = out.replace(ch, ch + r'\allowbreak{}')
    return out

def expl_tex(s):
    """explanation text: `code` -> texttt, $math$ kept, rest escaped"""
    s = s.replace('\\$', '\x00')
    parts = s.split('$')
    res = []
    for i, p in enumerate(parts):
        if i % 2 == 1:
            res.append('$' + p + '$'); continue
        segs = p.split('`')
        for j, g in enumerate(segs):
            if j % 2 == 1:
                res.append(r'\code{' + code_escape(g) + '}')
            else:
                for a, b in [('\\%', '%'), ('\\&', '&'), ('\\#', '#'), ('\\_', '_')]:
                    g = g.replace(a, b)
                g = g.replace('\\dots{}', '\x01').replace('\\dots', '\x01').replace('\\,', '\x02')
                g = tex_escape(g).replace('\x00', r'\$').replace('\x01', r'\dots{}').replace('\x02', r'\,')
                g = re.sub(r'"([^"]*)"', r"``\1''", g)
                g = re.sub(r'\*\*(.+?)\*\*', r'\\textbf{\1}', g)
                res.append(g)
    return ''.join(res)

lexer = PythonLexer()
def highlight(line):
    stripped = line.lstrip(' ')
    n = len(line) - len(stripped)
    out = [r'\ind{%d}' % n] if n else []
    for ttype, val in lexer.get_tokens(stripped):
        val = val.rstrip('\n')
        if not val: continue
        e = code_escape(val)
        if ttype in Token.Keyword or ttype in Token.Operator.Word:
            out.append(r'\PYk{%s}' % e)
        elif ttype in Token.Literal.String:
            out.append(r'\PYs{%s}' % e)
        elif ttype in Token.Literal.Number:
            out.append(r'\PYn{%s}' % e)
        elif ttype in Token.Name.Builtin or ttype in Token.Name.Function:
            out.append(r'\PYb{%s}' % e)
        elif ttype in Token.Comment:
            out.append(r'\PYc{%s}' % e)
        else:
            out.append(e)
    return ''.join(out)

def build(name):
    src = open(os.path.join(ROOT, 'projects', name + '.txt')).read().splitlines()
    clean, rows, caps = [], [], []
    num = 0
    for line in src:
        if line.startswith('##STEP'):
            title = line[6:].strip()
            rows.append(r'\multicolumn{3}{@{}>{\columncolor{ink}}l@{}}{\stephead{%s}}\\' % expl_tex(title))
            if clean and clean[-1] != '': clean.append('')
            clean.append('# ' + '-' * 4 + ' ' + title + ' ' + '-' * 4)
            continue
        if line.startswith('#%FIG'):
            caps.append(line[5:].strip()); continue
        if '#:' in line:
            code, expl = line.split('#:', 1)
            code = code.rstrip()
            expl = expl.strip()
        else:
            code, expl = line.rstrip(), ''
        clean.append(code)
        if code.strip() == '' and not expl:
            continue
        num += 1
        shade = r'\rowcolor{vellum}' if num % 2 == 0 else ''
        rows.append(r'%s\textcolor{inkfaint}{%d} & %s & %s\\' % (shade, num, highlight(code), expl_tex(expl)))
    os.makedirs(os.path.join(ROOT, 'code'), exist_ok=True)
    os.makedirs(os.path.join(ROOT, 'gen'), exist_ok=True)
    os.makedirs(os.path.join(ROOT, 'out'), exist_ok=True)
    script = os.path.join(ROOT, 'code', name + '.py')
    open(script, 'w').write('\n'.join(clean).strip() + '\n')
    with open(os.path.join(ROOT, 'gen', name + '_code.tex'), 'w') as f:
        f.write('\\begin{codetable}\n' + '\n'.join(rows) + '\n\\end{codetable}\n')
    # run it
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'runner.py'), script, name],
                       capture_output=True, text=True, cwd=os.path.join(ROOT, 'out'), timeout=900)
    if r.returncode != 0:
        print(r.stdout[-3000:]); print(r.stderr[-5000:]); raise SystemExit('FAILED ' + name)
    out = r.stdout.rstrip('\n')
    # wrap overly long output lines
    lines = []
    for l in out.splitlines():
        while len(l) > 92:
            lines.append(l[:92]); l = '  ' + l[92:]
        lines.append(l)
    open(os.path.join(ROOT, 'out', name + '.txt'), 'w').write('\n'.join(lines) + '\n')
    nfig = len([f for f in os.listdir(os.path.join(ROOT, 'out')) if re.match(name + r'_fig\d+\.pdf$', f)])
    with open(os.path.join(ROOT, 'gen', name + '_figs.tex'), 'w') as f:
        for k in range(1, nfig + 1):
            cap = caps[k - 1] if k - 1 < len(caps) else 'Output figure %d.' % k
            f.write('\\fig[0.78]{out/%s_fig%d.pdf}{%s}\n' % (name, k, expl_tex(cap)))
    print(f'{name}: {num} code lines, {nfig} figures, {len(lines)} output lines')

if __name__ == '__main__':
    for n in sys.argv[1:]:
        build(n)
