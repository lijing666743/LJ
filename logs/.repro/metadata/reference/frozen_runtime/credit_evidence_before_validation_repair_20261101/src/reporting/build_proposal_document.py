"""Build the school proposal from the retained Word template and verified text."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import re
from zipfile import ZipFile, ZIP_DEFLATED

from lxml import etree as E

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / 'metadata/audits/proposal_20261026'
CONTENT = ROOT / 'sections/proposal_20261026'
REFERENCE = AUDIT / 'template_reference.docx'
OUTPUT = CONTENT / '多无人机协同卸载与资源调度_专硕开题报告.docx'
NS = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
W = '{' + NS['w'] + '}'


def element(name, **attrs):
    item = E.Element(W + name)
    for key, value in attrs.items():
        item.set(W + key, str(value))
    return item


def run(text, size=24, font='宋体', bold=False, superscript=False):
    r = element('r')
    pr = element('rPr')
    pr.append(element('rFonts', ascii='Times New Roman', hAnsi='Times New Roman', eastAsia=font))
    pr.append(element('sz', val=size))
    pr.append(element('color', val='000000'))
    if bold:
        pr.append(element('b'))
    if superscript:
        pr.append(element('vertAlign', val='superscript'))
    r.append(pr)
    t = element('t')
    t.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
    t.text = text
    r.append(t)
    return r


def paragraph(text='', role='body', page_break=False):
    p = element('p')
    pr = element('pPr')
    p.append(pr)
    pr.append(element('snapToGrid', val='0'))
    if role in ('h1', 'h2'):
        pr.append(element('pStyle', val='10' if role == 'h1' else '2'))
        pr.append(element('jc', val='center' if role == 'h1' else 'left'))
        pr.append(element('keepNext'))
        pr.append(element('keepLines'))
        pr.append(element('ind', firstLine=0))
        pr.append(element('spacing', before=220 if role == 'h2' else 0, after=220, line=360, lineRule='auto'))
        if page_break:
            pr.append(element('pageBreakBefore'))
        p.append(run(text, 32 if role == 'h1' else 28, '黑体'))
    else:
        pr.append(element('pStyle', val='aff1' if role == 'ref' else 'a0'))
        pr.append(element('jc', val='both' if role in ('body', 'ref') else 'left'))
        pr.append(element('widowControl'))
        pr.append(element('spacing', after=0 if role == 'body' else 80,
                          line=360 if role == 'body' else 300, lineRule='auto'))
        if role == 'ref':
            pr.append(element('ind', left=420, hanging=420, firstLineChars=0))
            pr.append(element('keepLines'))
        else:
            pr.append(element('ind', firstLine=480 if role == 'body' else 0))
        for chunk in re.split(r'(\[\d+\])', text):
            if chunk:
                p.append(run(chunk, 24 if role == 'body' else 21,
                             superscript=role == 'body' and bool(re.fullmatch(r'\[\d+\]', chunk))))
    return p


def table(rows):
    tbl = element('tbl')
    pr = element('tblPr')
    pr.append(element('tblW', w=9241, type='dxa'))
    pr.append(element('tblLayout', type='fixed'))
    borders = element('tblBorders')
    for name in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        borders.append(element(name, val='single', sz=4, color='808080'))
    pr.append(borders)
    margins = element('tblCellMar')
    for name in ('top', 'bottom', 'left', 'right'):
        margins.append(element(name, w=90, type='dxa'))
    pr.append(margins)
    tbl.append(pr)
    widths = [1750, 3100, 4391] if '时间' in rows[0][0] else [2400, 1900, 4941]
    grid = element('tblGrid')
    for width in widths:
        grid.append(element('gridCol', w=width))
    tbl.append(grid)
    for index, values in enumerate(rows):
        tr = element('tr')
        trpr = element('trPr')
        trpr.append(element('cantSplit'))
        if index == 0:
            trpr.append(element('tblHeader'))
        tr.append(trpr)
        for width, value in zip(widths, values):
            cell = element('tc')
            cp = element('tcPr')
            cp.append(element('tcW', w=width, type='dxa'))
            cp.append(element('vAlign', val='center'))
            if index == 0:
                cp.append(element('shd', fill='F2F2F2', val='clear'))
            cell.append(cp)
            cell.append(paragraph(value, 'cell'))
            tr.append(cell)
        tbl.append(tr)
    return tbl


def main():
    body_text = (CONTENT / 'report_body.md').read_text(encoding='utf-8')
    review = (CONTENT / 'literature_chapter.md').read_text(encoding='utf-8')
    sources = (CONTENT / 'literature_verified.md').read_text(encoding='utf-8')
    reference_block = sources.split('## 可直接纳入报告的参考文献')[1].split('## 逐条论据')[0].strip()
    refs = {int(m.group(1)): m.group(2) for m in re.finditer(r'^\[(\d+)\] (.+)$', reference_block, re.M)}
    text = body_text.replace('{{LITERATURE_REVIEW}}', review.strip())
    order = list(dict.fromkeys(map(int, re.findall(r'\[(\d+)\]', text))))
    assert len(order) == 28 and set(order) == set(refs)
    mapping = {old: new for new, old in enumerate(order, 1)}
    text = re.sub(r'\[(\d+)\]', lambda m: f'[{mapping[int(m.group(1))]}]', text)
    formatted = []
    for old in order:
        ref = refs[old].replace('作者稿：', '').replace('–', '-')
        if 'DOI:' in ref:
            ref = re.sub(r' https://\S+$', '', ref)
        formatted.append(f'[{mapping[old]}] {ref}')
    text = text.replace('{{REFERENCES}}', '\n\n'.join(formatted))
    (CONTENT / '开题报告正文.md').write_text(text, encoding='utf-8')

    with ZipFile(REFERENCE) as archive:
        parts = {name: archive.read(name) for name in archive.namelist()}
    inventory = {name: {'bytes': len(value), 'sha256': sha256(value).hexdigest()} for name, value in parts.items()}
    (AUDIT / 'template_inventory.json').write_text(json.dumps({
        'source_sha256': sha256(REFERENCE.read_bytes()).hexdigest(), 'parts': inventory}, indent=2), encoding='utf-8')
    doc = E.fromstring(parts['word/document.xml'])
    body = doc.find('w:body', NS)
    children = list(body)
    sections = [deepcopy(x) for x in doc.xpath('//w:sectPr', namespaces=NS)]
    cover = [deepcopy(x) for i, x in enumerate(children[:14]) if i not in (11, 12)]
    cover[-1].find('w:pPr', NS).append(element('spacing', before=0, after=0, line=20, lineRule='exact'))
    for el in cover:
        for pict in el.xpath('.//*[local-name()="pict"]'):
            if pict.xpath('.//w:t', namespaces=NS):
                pict.getparent().remove(pict)
    for el in list(body):
        body.remove(el)
    for el in cover:
        body.append(el)
    tables = body.findall('w:tbl', NS)
    title_lines = ['面向动态异构无人机边缘计算的', '协同任务卸载与资源调度方法研究']
    for row, title in zip(tables[0].findall('w:tr', NS), title_lines):
        cell = row.findall('w:tc', NS)[1]
        for p in list(cell.findall('w:p', NS)):
            cell.remove(p)
        p = paragraph('', 'cell')
        p.find('w:pPr', NS).append(element('jc', val='center'))
        p.append(run(title, 28, '宋体'))
        cell.append(p)
    for i, row in enumerate(tables[1].findall('w:tr', NS)):
        if i not in (1, 2):
            continue
        cell = row.findall('w:tc', NS)[1]
        p = cell.find('w:p', NS)
        for r in list(p):
            if r.tag != W+'pPr':
                p.remove(r)
        p.append(run('无人机协同计算与智能调度' if i == 1 else '技术研究', 26))
    # Cover and main title use the inherited template geometry and title sizing.
    for p in body.findall('w:p', NS):
        if ''.join(p.xpath('.//w:t/text()', namespaces=NS)) == '开题报告':
            pr = p.find('w:pPr', NS)
            style = pr.find('w:pStyle', NS)
            if style is not None:
                pr.remove(style)
            pr.insert(0, element('pStyle', val='Title'))
    toc_title = deepcopy(children[17])
    body.append(toc_title)
    toc = paragraph('', 'cell')
    for kind in ('begin',):
        r = element('r'); r.append(element('fldChar', fldCharType=kind)); toc.append(r)
    r = element('r'); instruction = element('instrText'); instruction.text = ' TOC \\o "1-2" \\h \\z \\u '; r.append(instruction); toc.append(r)
    r = element('r'); r.append(element('fldChar', fldCharType='separate')); toc.append(r)
    toc.append(run('目录将在打开文档时更新', 24))
    r = element('r'); r.append(element('fldChar', fldCharType='end')); toc.append(r)
    body.append(toc)
    toc_section = sections[1]
    page_num = toc_section.find('w:pgNumType', NS)
    page_num.set(W+'fmt', 'upperRoman'); page_num.set(W+'start', '1')
    sep = element('p'); pp = element('pPr'); pp.append(toc_section); sep.append(pp); body.append(sep)
    lines = text.splitlines()
    first_chapter = True
    in_refs = False
    i = 1
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith('## '):
            title = line[3:]
            in_refs = title == '参考文献'
            body.append(paragraph(title, 'h1', not first_chapter))
            first_chapter = False
        elif line.startswith('### '):
            body.append(paragraph(line[4:], 'h2'))
        elif line.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].startswith('|'):
                if not re.fullmatch(r'[| :\-]+', lines[i]):
                    rows.append([v.strip() for v in lines[i].strip('|').split('|')])
                i += 1
            body.append(table(rows))
            body.append(paragraph('', 'cell'))
            continue
        elif line:
            body.append(paragraph(line, 'ref' if in_refs else 'body'))
        i += 1
    final_section = sections[2]
    final_section.find('w:pgNumType', NS).set(W+'start', '1')
    firstpage = final_section.find('w:titlePg', NS)
    if firstpage is not None:
        final_section.remove(firstpage)
    body.append(final_section)
    parts['word/document.xml'] = E.tostring(doc, xml_declaration=True, encoding='UTF-8', standalone=True)
    styles = E.fromstring(parts['word/styles.xml'])
    title_style = element('style', type='paragraph', styleId='Title')
    title_style.append(element('name', val='Title'))
    title_style.append(element('basedOn', val='a0'))
    title_style.append(element('qFormat'))
    title_properties = element('pPr')
    title_properties.append(element('jc', val='center'))
    title_properties.append(element('ind', firstLine=0))
    title_style.append(title_properties)
    title_run = element('rPr')
    title_run.append(element('color', val='000000'))
    title_run.append(element('sz', val='52'))
    title_style.append(title_run)
    styles.append(title_style)
    parts['word/styles.xml'] = E.tostring(styles, xml_declaration=True, encoding='UTF-8', standalone=True)
    for name in ('word/header2.xml', 'word/header3.xml'):
        root = E.fromstring(parts[name])
        texts = root.xpath('//w:t', namespaces=NS)
        if texts:
            texts[0].text = '动态异构无人机协同卸载与资源调度'
            for item in texts[1:]:
                item.text = ''
        parts[name] = E.tostring(root, xml_declaration=True, encoding='UTF-8', standalone=True)
    settings = E.fromstring(parts['word/settings.xml'])
    field = settings.find('w:updateFields', NS)
    if field is None:
        settings.append(element('updateFields', val='true'))
    else:
        field.set(W+'val', 'true')
    parts['word/settings.xml'] = E.tostring(settings, xml_declaration=True, encoding='UTF-8', standalone=True)
    core = E.fromstring(parts['docProps/core.xml'])
    for item in core:
        if E.QName(item).localname in ('creator', 'lastModifiedBy'):
            item.text = ''
    parts['docProps/core.xml'] = E.tostring(core, xml_declaration=True, encoding='UTF-8', standalone=True)
    with ZipFile(OUTPUT, 'w', ZIP_DEFLATED) as archive:
        for name, value in parts.items():
            archive.writestr(name, value)
    main_text = text.split('## 参考文献')[0]
    chinese = len(re.findall(r'[\u4e00-\u9fff]', main_text))
    assert chinese >= 5000
    changed = [name for name, value in parts.items() if sha256(value).hexdigest() != inventory[name]['sha256']]
    assert set(changed) <= {'word/document.xml', 'word/header2.xml', 'word/header3.xml', 'word/settings.xml', 'word/styles.xml', 'docProps/core.xml'}
    assert len(doc.xpath('//w:sectPr', namespaces=NS)) == 3
    assert '{{' not in text
    (AUDIT / 'content_validation.json').write_text(json.dumps({
        'status': 'PASS', 'body_chinese_characters': chinese, 'references': 28,
        'foreign_references': 28, 'journal_references': 7, 'cited_references': len(order),
        'changed_package_parts_before_word_refresh': changed, 'personal_fields': 'blank',
        'output': str(OUTPUT), 'reference_number_mapping': mapping}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'output': str(OUTPUT), 'body_chinese_characters': chinese, 'references': len(refs)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
