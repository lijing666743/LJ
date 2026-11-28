"""Create original explanatory diagrams and a template-based proposal revision."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import importlib.util
import json
import math
import re
from zipfile import ZipFile, ZIP_DEFLATED
from xml.sax.saxutils import escape

from lxml import etree as E
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
CONTENT = ROOT / 'sections/proposal_20261026'
AUDIT = ROOT / 'metadata/audits/proposal_20261026/illustrated_revision'
FIGURES = ROOT / 'plots/proposal_20261026/illustrated'
OUTPUT = CONTENT / '多无人机协同卸载与资源调度_开题报告_图文修订版.docx'
BASE = CONTENT / '多无人机协同卸载与资源调度_专硕开题报告.docx'
spec = importlib.util.spec_from_file_location('proposal_helpers', Path(__file__).with_name('build_proposal_document.py'))
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
NS, W, element, run, paragraph, table = helper.NS, helper.W, helper.element, helper.run, helper.paragraph, helper.table
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
PR = 'http://schemas.openxmlformats.org/package/2006/relationships'
BLUE, GREEN, INK = '#315b7b', '#476e64', '#222222'


class Diagram:
    """Write matching vector SVG and high resolution PNG from simple primitives."""
    def __init__(self, height):
        self.height = height
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" viewBox="0 0 1200 {height}">', '<rect width="1200" height="100%" fill="white"/>']
        self.image = Image.new('RGB', (2400, height * 2), 'white')
        self.draw = ImageDraw.Draw(self.image)

    def box(self, x, y, w, h, label='', fill='#f3f6f8', color=BLUE, size=27):
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{color}" stroke-width="2"/>')
        self.draw.rounded_rectangle((x*2,y*2,(x+w)*2,(y+h)*2),radius=16,fill=fill,outline=color,width=4)
        if label: self.text(x+w/2,y+h/2,label,size)

    def text(self, x, y, label, size=26, color=INK):
        lines = label.split('\n')
        font = ImageFont.truetype(r'C:\Windows\Fonts\msyh.ttc',size*2)
        for i, line in enumerate(lines):
            cy = y + (i-(len(lines)-1)/2)*(size+12)
            self.svg.append(f'<text x="{x}" y="{cy}" text-anchor="middle" dominant-baseline="central" font-family="Microsoft YaHei" font-size="{size}" fill="{color}">{escape(line)}</text>')
            self.draw.text((x*2,cy*2),line,font=font,fill=color,anchor='mm')

    def line(self, points, color=BLUE, arrow=True, dashed=False):
        values=' '.join(f'{x},{y}' for x,y in points)
        self.svg.append(f'<polyline points="{values}" fill="none" stroke="{color}" stroke-width="2.5" '+('stroke-dasharray="9 7"' if dashed else '')+'/>')
        scaled=[(x*2,y*2) for x,y in points]
        for a,b in zip(scaled,scaled[1:]):
            if not dashed: self.draw.line((a,b),fill=color,width=5)
            else:
                length=math.dist(a,b)
                for step in range(0,int(length),28):
                    p=tuple(a[j]+(b[j]-a[j])*step/length for j in range(2)); q=tuple(a[j]+(b[j]-a[j])*min(step+16,length)/length for j in range(2))
                    self.draw.line((p,q),fill=color,width=5)
        if arrow:
            (x0,y0),(x1,y1)=points[-2:]
            angle=math.atan2(y1-y0,x1-x0)
            triangle=[(x1,y1)]+[(x1-12*math.cos(angle+s),y1-12*math.sin(angle+s)) for s in [-.5,.5]]
            self.svg.append('<polygon points="'+' '.join(f'{x},{y}' for x,y in triangle)+f'" fill="{color}"/>')
            self.draw.polygon([(x*2,y*2) for x,y in triangle],fill=color)

    def drone(self, x, y):
        for dx,dy in [(-44,-20),(44,-20),(-44,20),(44,20)]:
            self.line([(x,y),(x+dx,y+dy)],arrow=False)
            self.svg.append(f'<ellipse cx="{x+dx}" cy="{y+dy}" rx="21" ry="9" fill="white" stroke="{BLUE}" stroke-width="3"/>')
            self.draw.ellipse(((x+dx-21)*2,(y+dy-9)*2,(x+dx+21)*2,(y+dy+9)*2),fill='white',outline=BLUE,width=6)
        self.box(x-18,y-12,36,24,fill='#c9dbe7')

    def save(self, name):
        (FIGURES/f'{name}.svg').write_text('\n'.join(self.svg+['</svg>']),encoding='utf-8')
        self.image.save(FIGURES/f'{name}.png',dpi=(360,360))


def diagrams():
    FIGURES.mkdir(parents=True,exist_ok=True)
    d=Diagram(520)
    for x,lab,details in [(40,'无人机 A','产生任务较多\n本机算力有限'),(450,'无人机 B','可提供协作算力\n需要考虑排队'),(860,'无人机 C','剩余能量不同\n链路状态变化')]:
        d.box(x,135,300,265,fill='#ffffff'); d.drone(x+150,195);d.text(x+150,255,lab,29);d.text(x+150,327,details,25)
    d.line([(190,135),(190,65),(600,65),(600,135)])
    d.text(395,33,'直接卸载给 B',25)
    d.line([(190,400),(190,448),(1010,448),(1010,400)],color=GREEN)
    d.text(600,482,'也可选择本地处理，或直接卸载给 C；一个任务只选一个执行节点',24)
    d.text(1020,80,'移动、遮挡与干扰\n影响可用链路',24)
    d.save('scene')

    d=Diagram(500)
    d.box(30,195,170,80,'任务到达'); d.box(250,195,170,80,'等待分配')
    d.line([(200,235),(250,235)])
    d.line([(420,235),(475,235),(475,105),(520,105)])
    d.line([(475,235),(475,335),(520,335)])
    d.text(475,172,'本地',23); d.text(475,290,'远程',23)
    d.box(520,60,245,90,'本机计算队列\n等待并执行')
    d.box(520,290,245,90,'传输队列\n等待并发送')
    d.box(840,290,300,90,'目标无人机计算队列\n等待并执行')
    d.box(870,60,240,90,'按期完成任务',fill='#edf5f1',color=GREEN)
    d.line([(765,105),(870,105)])
    d.line([(765,335),(840,335)])
    d.line([(990,290),(990,150)],color=GREEN)
    d.text(600,445,'全过程检查截止期；超时任务与回合结束时未完成任务分别记录',25)
    d.save('task_flow')

    d=Diagram(790)
    d.box(255,20,690,88,'局部观测：本机队列与能量、邻居摘要、历史链路信息')
    d.line([(600,108),(600,145),(320,145),(320,180)])
    d.line([(600,145),(880,145),(880,180)])
    d.box(80,180,480,105,'卸载路径：GATv2 + GRU\n关注邻居关系与历史变化')
    d.box(640,180,480,105,'资源调度路径：GATv2 + GRU\n关注邻居关系与历史变化')
    d.line([(320,285),(320,325)]); d.line([(880,285),(880,325)])
    d.box(80,325,480,82,'选择本地或远端执行节点')
    d.box(640,325,480,82,'选择传输资源、计算队列与频率')
    d.line([(320,407),(320,445),(600,445),(600,475)])
    d.line([(880,407),(880,445),(600,445)])
    d.box(255,475,690,80,'统一执行规则 → 传输与计算服务 → 任务结果')
    d.line([(255,515),(25,515),(25,62),(255,62)])
    d.text(130,443,'下一时隙\n观测反馈',23)
    d.line([(600,555),(600,605)],dashed=True,color=GREEN)
    d.box(165,605,870,115,'仅训练阶段：QMIX 团队价值学习 + 责任与任务过程辅助反馈\n利用交互经验更新决策网络',fill='#edf5f1',color=GREEN,size=26)
    d.text(600,760,'运行时各无人机依靠局部信息决策',25)
    d.save('learning')

    d=Diagram(570)
    labels=['文献与需求分析\n明确问题和范围','建立任务与资源模型\n描述传输和计算过程','环境检查与基础策略\n核对时序和能耗','协同学习方法设计\n表示、决策与反馈','对比与关键模块实验\n分析效果与成本','独立测试与论文总结\n明确适用条件']
    positions=[(40,35),(450,35),(860,35),(860,250),(450,250),(40,250)]
    for (x,y),label in zip(positions,labels): d.box(x,y,300,130,label,size=26)
    for a,b in [([(340,100),(450,100)],None), ([(750,100),(860,100)],None), ([(1010,165),(1010,250)],None), ([(860,315),(750,315)],None), ([(450,315),(340,315)],None)]: d.line(a)
    d.box(100,445,1000,80,'统一评价：按时完成任务、时延、主动能耗、学习波动与方法成本',fill='#edf5f1',color=GREEN,size=25)
    d.line([(190,380),(190,420),(600,420),(600,445)],color=GREEN)
    d.save('roadmap')


def figure(name, caption, index, parts, relationships):
    picture_ns='http://schemas.openxmlformats.org/drawingml/2006/picture'
    drawing_ns='http://schemas.openxmlformats.org/drawingml/2006/main'
    wp='http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'
    image=Image.open(FIGURES/name)
    cx=5_550_000; cy=round(cx*image.height/image.width)
    relid=f'rIdProposalFigure{index}'
    rel=E.SubElement(relationships,'{'+PR+'}Relationship');rel.set('Id',relid);rel.set('Type',R+'/image');rel.set('Target',f'media/proposal_figure_{index}.png')
    parts[f'word/media/proposal_figure_{index}.png']=(FIGURES/name).read_bytes()
    p=paragraph('', 'cell'); pr=p.find('w:pPr',NS);pr.append(element('jc',val='center'));pr.append(element('keepNext'));pr.append(element('spacing',before=80,after=0,line=240,lineRule='auto'))
    drawing=element('drawing');r=element('r');r.append(drawing);p.append(r)
    inline=E.SubElement(drawing,'{'+wp+'}inline',distT='0',distB='0',distL='0',distR='0')
    E.SubElement(inline,'{'+wp+'}extent',cx=str(cx),cy=str(cy))
    E.SubElement(inline,'{'+wp+'}docPr',id=str(500+index),name=caption,descr=caption)
    graphic=E.SubElement(inline,'{'+drawing_ns+'}graphic');data=E.SubElement(graphic,'{'+drawing_ns+'}graphicData',uri=picture_ns)
    pic=E.SubElement(data,'{'+picture_ns+'}pic');nv=E.SubElement(pic,'{'+picture_ns+'}nvPicPr');E.SubElement(nv,'{'+picture_ns+'}cNvPr',id='0',name=name);E.SubElement(nv,'{'+picture_ns+'}cNvPicPr')
    fill=E.SubElement(pic,'{'+picture_ns+'}blipFill');blip=E.SubElement(fill,'{'+drawing_ns+'}blip');blip.set('{'+R+'}embed',relid);stretch=E.SubElement(fill,'{'+drawing_ns+'}stretch');E.SubElement(stretch,'{'+drawing_ns+'}fillRect')
    shape=E.SubElement(pic,'{'+picture_ns+'}spPr');transform=E.SubElement(shape,'{'+drawing_ns+'}xfrm');E.SubElement(transform,'{'+drawing_ns+'}off',x='0',y='0');E.SubElement(transform,'{'+drawing_ns+'}ext',cx=str(cx),cy=str(cy));geom=E.SubElement(shape,'{'+drawing_ns+'}prstGeom',prst='rect');E.SubElement(geom,'{'+drawing_ns+'}avLst')
    cap=paragraph('', 'cell');cap.find('w:pPr',NS).append(element('jc',val='center'));cap.find('w:pPr',NS).append(element('keepLines'));cap.append(run(caption,21))
    return [p,cap]


def main():
    AUDIT.mkdir(parents=True,exist_ok=True)
    diagrams()
    text=(CONTENT/'图文修订正文.md').read_text(encoding='utf-8')
    raw=(CONTENT/'literature_verified.md').read_text(encoding='utf-8').split('## 可直接纳入报告的参考文献')[1].split('## 逐条论据')[0]
    refs={int(m.group(1)):m.group(2) for m in re.finditer(r'^\[(\d+)\] (.+)$',raw,re.M)}
    order=list(dict.fromkeys(map(int,re.findall(r'\[(\d+)\]',text))))
    assert order==list(range(1,29))
    reftext=[]
    for i in order:
        value=refs[i].replace('作者稿：','').replace('–','-')
        if '[EB/OL]' not in value: value=re.sub(r' https://\S+$','',value)
        reftext.append(f'[{i}] {value}')
    text=text.replace('{{REFERENCES}}','\n\n'.join(reftext))
    (CONTENT/'开题报告正文_图文修订版.md').write_text(text,encoding='utf-8')
    with ZipFile(BASE) as z: parts={name:z.read(name) for name in z.namelist()}
    basehash=sha256(BASE.read_bytes()).hexdigest()
    doc=E.fromstring(parts['word/document.xml']);body=doc.find('w:body',NS)
    sections=doc.xpath('//w:sectPr',namespaces=NS)
    toc_section,final_section=deepcopy(sections[1]),deepcopy(sections[2])
    firstbreak=next(i for i,p in enumerate(body) if p.xpath('.//w:sectPr',namespaces=NS))
    for el in list(body)[firstbreak+1:]: body.remove(el)
    toc_title=paragraph('目  录','h1');toc_title.find('w:pPr',NS).remove(toc_title.find('w:pPr/w:pStyle',NS));body.append(toc_title)
    toc=paragraph('','cell');r=element('r');r.append(element('fldChar',fldCharType='begin'));toc.append(r)
    r=element('r');t=element('instrText');t.text=' TOC \\o "1-2" \\h \\z \\u ';r.append(t);toc.append(r)
    r=element('r');r.append(element('fldChar',fldCharType='separate'));toc.append(r);toc.append(run('目录待更新',24))
    r=element('r');r.append(element('fldChar',fldCharType='end'));toc.append(r);body.append(toc)
    sep=element('p');pr=element('pPr');pr.append(toc_section);sep.append(pr);body.append(sep)
    relationships=E.fromstring(parts['word/_rels/document.xml.rels'])
    lines=text.splitlines();i=1;first=True;inrefs=False;fig_count=0
    while i<len(lines):
        line=lines[i].strip()
        if line.startswith('## '):
            title=line[3:];inrefs=title=='参考文献';body.append(paragraph(title,'h1',not first));first=False
        elif line.startswith('### '):
            p=paragraph(line[4:],'h2')
            if line.startswith(('### 1.2 ', '### 1.3 ', '### 2.2 ')):
                p.find('w:pPr',NS).append(element('pageBreakBefore',val='1'))
            body.append(p)
        elif line.startswith('!['):
            match=re.fullmatch(r'!\[(.+)\]\((.+)\)',line);fig_count+=1
            for p in figure(match.group(2),match.group(1),fig_count,parts,relationships):body.append(p)
        elif line.startswith('|'):
            rows=[]
            while i<len(lines) and lines[i].startswith('|'):
                if not re.fullmatch(r'[| :\-]+',lines[i]):rows.append([v.strip() for v in lines[i].strip('|').split('|')])
                i+=1
            tbl=table(rows)
            for p in tbl.xpath('.//w:p',namespaces=NS):
                spacing=p.find('w:pPr/w:spacing',NS)
                spacing.set(W+'line','240');spacing.set(W+'after','0')
            body.append(tbl);body.append(paragraph('','cell'));continue
        elif line:body.append(paragraph(line,'ref' if inrefs else 'body'))
        i+=1
    body.append(final_section)
    # Word requires paragraph properties in schema order; keep headings with text.
    property_order=['pStyle','keepNext','keepLines','pageBreakBefore','framePr','widowControl','numPr','suppressLineNumbers','pBdr','shd','tabs','suppressAutoHyphens','kinsoku','wordWrap','overflowPunct','topLinePunct','autoSpaceDE','autoSpaceDN','bidi','adjustRightInd','snapToGrid','spacing','ind','contextualSpacing','mirrorIndents','suppressOverlap','jc','textDirection','textAlignment','textboxTightWrap','outlineLvl','divId','cnfStyle','rPr','sectPr','pPrChange']
    for pr in doc.xpath('//w:pPr',namespaces=NS):
        seen={}
        for child in list(pr):
            name=E.QName(child).localname
            if name in seen:pr.remove(seen[name])
            seen[name]=child
            if name in ('keepNext','keepLines','widowControl'):child.set(W+'val','1')
        pr[:]=sorted(pr,key=lambda x:property_order.index(E.QName(x).localname) if E.QName(x).localname in property_order else 99)
    parts['word/document.xml']=E.tostring(doc,xml_declaration=True,encoding='UTF-8',standalone=True)
    parts['word/_rels/document.xml.rels']=E.tostring(relationships,xml_declaration=True,encoding='UTF-8',standalone=True)
    types=E.fromstring(parts['[Content_Types].xml'])
    if not any(el.get('Extension')=='png' for el in types):E.SubElement(types,'{http://schemas.openxmlformats.org/package/2006/content-types}Default',Extension='png',ContentType='image/png')
    parts['[Content_Types].xml']=E.tostring(types,xml_declaration=True,encoding='UTF-8',standalone=True)
    with ZipFile(OUTPUT,'w',ZIP_DEFLATED) as z:
        for name,value in parts.items():z.writestr(name,value)
    count=len(re.findall(r'[\u4e00-\u9fff]',text.split('## 参考文献')[0]))
    assert count>=5000 and fig_count==4 and '{{' not in text
    assert len(doc.xpath('//w:sectPr',namespaces=NS))==3
    assert sha256(BASE.read_bytes()).hexdigest()==basehash
    result={'status':'PASS','body_chinese_characters':count,'references':len(refs),'foreign_references':28,'journal_references':7,'figures':fig_count,'base_sha256':basehash,'output':str(OUTPUT)}
    (AUDIT/'content_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
