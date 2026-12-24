import bz2, re, time, xml.etree.ElementTree as ET

def clean(t):
    t = re.sub(r'<ref[^>]*/>', '', t)
    t = re.sub(r'<ref.*?</ref>', '', t, flags=re.S)
    t = re.sub(r'<!--.*?-->', '', t, flags=re.S)
    for _ in range(8):
        t2 = re.sub(r'\{\{[^{}]*\}\}', '', t, flags=re.S)
        if t2 == t: break
        t = t2
    t = re.sub(r'\{\|.*?\|\}', '', t, flags=re.S)
    t = re.sub(r'\[\[(?:File|Image|Category|Media|Template):[^\]]*\]\]', '', t, flags=re.I)
    t = re.sub(r'\[\[[^|\]]*\|([^\]]*)\]\]', r'\1', t)
    t = re.sub(r'\[\[([^\]]*)\]\]', r'\1', t)
    t = re.sub(r'\[https?://[^\s\]]+\s*([^\]]*)\]', r'\1', t)
    t = re.sub(r'\[https?://[^\]]+\]', '', t)
    t = t.replace("'''''", '').replace("'''", '').replace("''", '')
    t = re.sub(r'==+\s*([^=]*?)\s*==+', r' \1 . ', t)
    t = re.sub(r'<[^>]+>', ' ', t)
    t = t.replace('&nbsp;', ' ').replace('&amp;', '&').replace('&quot;', '"').replace('&#39;', "'")
    t = re.sub(r'\s+', ' ', t)
    return t.strip()

def tagname(e):
    return e.tag.split('}')[-1]

t0 = time.time(); n_art = 0; n_ch = 0
with bz2.open("data/simplewiki.xml.bz2", "rb") as f:
    out = open("data/simplewiki.txt", "w")
    for ev, el in ET.iterparse(f, events=("end",)):
        if tagname(el) == 'page':
            ns = None; title = ''; txt = None; redirect = False
            for ch in el:
                tg = tagname(ch)
                if tg == 'ns': ns = (ch.text or '').strip()
                elif tg == 'title': title = ch.text or ''
                elif tg == 'redirect': redirect = True
                elif tg == 'revision':
                    for r in ch:
                        if tagname(r) == 'text': txt = r.text or ''
            if ns == '0' and not redirect and txt:
                body = clean(txt)
                if len(body) > 40:
                    out.write(title.replace('\n', ' ') + ' . ' + body + '\n')
                    n_art += 1; n_ch += len(body)
            el.clear()
            if n_art and n_art % 20000 == 0:
                out.flush(); print(n_art, n_ch, '%.0fs' % (time.time() - t0), flush=True)
    out.close()
print("DONE", n_art, n_ch, "%.0fs" % (time.time() - t0))
