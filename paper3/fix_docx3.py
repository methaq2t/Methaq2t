"""Post-process a Claude Docs Word export for journal submission:
LaTeX code blocks -> Word equations (via pandoc), author block, single captions,
centred figures, inline sub/superscripts for whitelisted symbols.
Usage: python3 fix_docx3.py in.docx out.docx "K_L,K_C" "2"   (subscript tokens, bases for ^x superscripts)"""
import html, os, re, subprocess, sys, tempfile, zipfile

src, out, sub_tokens, sup_bases = sys.argv[1], sys.argv[2], sys.argv[3].split(','), sys.argv[4]
zin = zipfile.ZipFile(src)
x = zin.read('word/document.xml').decode('utf8')
if 'xmlns:m=' not in x[:3000]:
    x = x.replace('<w:document ', '<w:document xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" ', 1)
PARA = re.compile(r'<w:p(?: [^>]*)?>(?:(?!</w:p>).)*</w:p>', re.S)
def text(p): return html.unescape(''.join(re.findall(r'<w:t[^>]*>([^<]*)</w:t>', p)))

# 1. collect LaTeX blocks and convert them all with one pandoc run
codes = [text(m.group(0)) for m in PARA.finditer(x) if '<w:pStyle w:val="Code"/>' in m.group(0) and '\\' in text(m.group(0))]
with tempfile.TemporaryDirectory() as td:
    md = os.path.join(td, 'eq.md'); dx = os.path.join(td, 'eq.docx')
    clean = [c.replace('\\left\\lfloor', '\\lfloor').replace('\\right\\rfloor', '\\rfloor').replace('\\|', '\\parallel') for c in codes]
    open(md, 'w').write('\n\n'.join('$$' + c + '$$' for c in clean))
    subprocess.run(['pandoc', md, '-o', dx], check=True)
    eqs = re.findall(r'<m:oMathPara>.*?</m:oMathPara>', zipfile.ZipFile(dx).read('word/document.xml').decode('utf8'), re.S)
assert len(eqs) == len(codes), (len(eqs), len(codes))

cnt = {'eq': 0, 'caption': 0, 'byline': 0, 'center': 0}
def fix(m):
    p = m.group(0); t = text(p)
    if '<w:pStyle w:val="Code"/>' in p and '\\' in t:
        e = eqs[cnt['eq']]; cnt['eq'] += 1
        return '<w:p><w:pPr><w:spacing w:before="120" w:after="120"/></w:pPr>' + e + '</w:p>'
    if re.match(r'\w{3} \d{1,2}, 20\d\d ·', t):
        cnt['byline'] += 1
        lines = ['[Author 1]¹, [Author 2]²', '¹ [Department, University, City, Country]',
                 '² [Department, University, City, Country]', 'Corresponding author: [name, e-mail]']
        return ''.join('<w:p><w:pPr><w:spacing w:after="40"/></w:pPr><w:r><w:t xml:space="preserve">%s</w:t></w:r></w:p>' % l for l in lines)
    if re.match(r'Figure \d · ', t):
        cnt['caption'] += 1; return ''
    if '<w:drawing>' in p:
        cnt['center'] += 1
        if '<w:pPr>' in p: return p.replace('<w:pPr>', '<w:pPr><w:jc w:val="center"/>', 1)
        return re.sub(r'^(<w:p(?: [^>]*)?>)', r'\1<w:pPr><w:jc w:val="center"/></w:pPr>', p)
    return p
x = PARA.sub(fix, x)

subs = '|'.join(re.escape(s) for s in sub_tokens if s)
TOK = re.compile(r'(?<![\w.])(' + subs + r')(?!\w)|(?<=[' + sup_bases + r'])\^(\w)(?!\w)')
AFTER = ('<w:rtl', '<w:cs', '<w:em', '<w:lang', '<w:eastAsianLayout', '<w:specVanish')
def vert(inner, kind):
    tag = '<w:vertAlign w:val="%s"/>' % kind
    for a in AFTER:
        i = inner.find(a)
        if i >= 0: return inner[:i] + tag + inner[i:]
    return inner + tag
n = 0
def run_fix(m):
    global n
    r = m.group(0)
    if r.count('<w:t') != 1 or '<w:vertAlign' in r: return r
    tm = re.search(r'<w:t(?: [^>]*)?>([^<]*)</w:t>', r); t = tm.group(1)
    if not TOK.search(t): return r
    rp = re.search(r'<w:rPr>(.*?)</w:rPr>', r, re.S); inner = rp.group(1) if rp else ''
    def mk(s, kind=None):
        pr = vert(inner, kind) if kind else inner
        return '<w:r>%s<w:t xml:space="preserve">%s</w:t></w:r>' % ('<w:rPr>%s</w:rPr>' % pr if pr else '', s)
    outp, pos = [], 0
    for mm in TOK.finditer(t):
        if mm.group(1):
            base, s = mm.group(1).split('_', 1)
            outp += [mk(t[pos:mm.start()] + base), mk(s, 'subscript')]
        else:
            outp += [mk(t[pos:mm.start()]), mk(mm.group(2), 'superscript')]
        pos = mm.end(); n += 1
    outp.append(mk(t[pos:]))
    return ''.join(o for o in outp if '<w:t xml:space="preserve"></w:t>' not in o)
x = re.sub(r'<w:r(?: [^>]*)?>(?:(?!</w:r>).)*</w:r>', run_fix, x, flags=re.S)
cnt['scripts'] = n
print(cnt)
zout = zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED)
for it in zin.infolist():
    zout.writestr(it, x.encode('utf8') if it.filename == 'word/document.xml' else zin.read(it.filename))
zout.close()
