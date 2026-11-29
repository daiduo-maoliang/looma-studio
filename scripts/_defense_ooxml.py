"""Fill the editable Artifact Tool widescreen master with native DrawingML.

The small repository-owned master keeps offline rebuilds independent of Office,
Node, network services or a particular presentation renderer.
"""
from copy import deepcopy
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr
from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree as E
from PIL import Image

TEMPLATE = Path(__file__).with_name("templates") / "defense_layout.pptx"
P = "http://schemas.openxmlformats.org/presentationml/2006/main"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
L = "http://schemas.openxmlformats.org/package/2006/relationships"
C = "http://schemas.openxmlformats.org/package/2006/content-types"
NS = {"p": P, "a": A, "r": R}
def em(n): return round(n*9525)
def xfrm(x,y,w,h,prefix="a"):
    return f'<{prefix}:xfrm><a:off x="{em(x)}" y="{em(y)}"/><a:ext cx="{em(w)}" cy="{em(h)}"/></{prefix}:xfrm>'
def parse(x): return E.fromstring(x.encode() if isinstance(x,str) else x)
def fragment(x): return parse(f'<root xmlns:p="{P}" xmlns:a="{A}" xmlns:r="{R}">{x}</root>')[0]
def data(x): return E.tostring(x, encoding="utf-8", xml_declaration=True, standalone=True)
def rel(root,i,kind,target,external=False):
    e=E.SubElement(root,f'{{{L}}}Relationship',Id=i,Type=R+'/'+kind,Target=target)
    if external:e.set("TargetMode","External")
def paragraphs(txt,sz,bold,color,align="l",rid=None):
    link=f'<a:hlinkClick r:id="{rid}"/>' if rid else ''
    style=f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill><a:latin typeface="Microsoft YaHei"/><a:ea typeface="Microsoft YaHei"/>{link}'
    return ''.join(f'<a:p><a:pPr algn="{align}"><a:lnSpc><a:spcPts val="{round(sz*75*1.25)}"/></a:lnSpc><a:spcBef><a:spcPts val="0"/></a:spcBef><a:spcAft><a:spcPts val="0"/></a:spcAft></a:pPr><a:r><a:rPr lang="zh-CN" sz="{round(sz*75)}" b="{int(bold)}">{style}</a:rPr><a:t>{escape(line)}</a:t></a:r></a:p>' for line in str(txt).split('\n'))
def picture(id,rid,name,pos):
    return f'<p:pic><p:nvPicPr><p:cNvPr id="{id}" name={quoteattr(name)} descr={quoteattr(name)}/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill><p:spPr>{xfrm(*pos)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'
def textbox(id,name,pos,body,rid=None):
    link=f'<a:hlinkClick r:id="{rid}"/>' if rid else ""
    return f'<p:sp><p:nvSpPr><p:cNvPr id="{id}" name={quoteattr(name)}>{link}</p:cNvPr><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr>{xfrm(*pos)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr><p:txBody><a:bodyPr wrap="none" lIns="0" tIns="0" rIns="0" bIns="0" anchor="t"><a:noAutofit/></a:bodyPr><a:lstStyle/>{body}</p:txBody></p:sp>'
def table(id,pos,rows,colfrac):
    x,y,w,h=pos
    grid=''.join(f'<a:gridCol w="{em(w*f)}"/>' for f in colfrac)
    body=''
    for j,row in enumerate(rows):
        cells=''
        for k,val in enumerate(row):
            c='FFFFFF' if j==0 else '173542'; fill='13786F' if j==0 else ('EFF7F5' if j%2 else 'FFFFFF')
            t=paragraphs(val,20,not j or k==0,c)
            cells+=f'<a:tc><a:txBody><a:bodyPr/><a:lstStyle/>{t}</a:txBody><a:tcPr marL="{em(10)}" marR="{em(3)}" marT="0" marB="0" anchor="ctr"><a:solidFill><a:srgbClr val="{fill}"/></a:solidFill></a:tcPr></a:tc>'
        body+=f'<a:tr h="{em(h/len(rows))}">{cells}</a:tr>'
    return f'<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{id}" name="匿名盲评分组表"/><p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr>{xfrm(x,y,w,h,"p")}<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table"><a:tbl><a:tblPr/><a:tblGrid>{grid}</a:tblGrid>{body}</a:tbl></a:graphicData></a:graphic></p:graphicFrame>'

def write_deck(slides,path,*,title="曦源图像无缝拼接系统 · 结题答辩"):
    with ZipFile(TEMPLATE) as z: parts={n:z.read(n) for n in z.namelist()}
    base=parse(parts["ppt/slides/slide1.xml"]); notes=parse(parts["ppt/notesSlides/notesSlide1.xml"])
    pres=parse(parts["ppt/presentation.xml"]); prels=parse(parts["ppt/_rels/presentation.xml.rels"]); ct=parse(parts["[Content_Types].xml"])
    ids=pres.find("p:sldIdLst",NS); ids.clear()
    for r in list(prels):
        if r.get("Type")==R+"/slide":prels.remove(r)
    for r in list(ct):
        if r.get("PartName") in ("/ppt/slides/slide1.xml","/ppt/notesSlides/notesSlide1.xml"):ct.remove(r)
    E.SubElement(ct,f'{{{C}}}Default',Extension='png',ContentType='image/png')
    media={}
    for i,s in enumerate(slides,1):
        slide=deepcopy(base)
        slide.find(".//p:bg//a:srgbClr",NS).set("val",s["bg"])
        tree=slide.find(".//p:spTree",NS)
        tree.remove(tree.find("p:sp",NS))
        rs=E.Element(f'{{{L}}}Relationships',nsmap={None:L})
        rel(rs,"layout","slideLayout","../slideLayouts/slideLayout6.xml")
        rel(rs,"note","notesSlide",f"../notesSlides/notesSlide{i}.xml")
        for id,(kind,pos,args) in enumerate(s["elements"],2):
            x,y,w,h=pos
            if min(x,y)<0 or min(w,h)<=0 or x+w>1280.1 or y+h>720.1:raise ValueError(f"Slide {i} bounds: {pos}")
            if kind=="text":
                txt,sz,bd,col,align,link=args
                rid=f"link{id}" if link else None
                if link:rel(rs,rid,"hyperlink",link,True)
                obj=textbox(id,str(txt)[:48],pos,paragraphs(txt,sz,bd,col,align),rid)
            elif kind=="table":
                obj=table(id,pos,*args)
            else:
                src,alt=args
                if src not in media:
                    n=f"image{len(media)+1}.png";media[src]=n;parts["ppt/media/"+n]=src.read_bytes()
                rid=f"image{id}";rel(rs,rid,"image","../media/"+media[src])
                with Image.open(src) as im: a,b=im.size
                k=min(w/a,h/b)
                obj=picture(id,rid,alt,(x+(w-a*k)/2,y+(h-b*k)/2,a*k,b*k))
            tree.append(fragment(obj))
        nroot=deepcopy(notes)
        nroot.find(".//a:t",NS).text=s["note"]
        nr=E.Element(f'{{{L}}}Relationships',nsmap={None:L})
        rel(nr,"slide","slide",f"../slides/slide{i}.xml");rel(nr,"master","notesMaster","../notesMasters/notesMaster1.xml")
        for key,tree0 in [(f'ppt/slides/slide{i}.xml',slide),(f'ppt/slides/_rels/slide{i}.xml.rels',rs),
                          (f'ppt/notesSlides/notesSlide{i}.xml',nroot),(f'ppt/notesSlides/_rels/notesSlide{i}.xml.rels',nr)]:
            parts[key]=data(tree0)
        E.SubElement(ids,f'{{{P}}}sldId',id=str(255+i),attrib={f'{{{R}}}id':f's{i}'})
        rel(prels,f"s{i}","slide",f"slides/slide{i}.xml")
        for typ,pth in [('slide',f'slides/slide{i}'),('notesSlide',f'notesSlides/notesSlide{i}')]:
            E.SubElement(ct,f'{{{C}}}Override',PartName=f'/ppt/{pth}.xml',ContentType=f'application/vnd.openxmlformats-officedocument.presentationml.{typ}+xml')
    for n,d in [('ppt/presentation.xml',pres),('ppt/_rels/presentation.xml.rels',prels),('[Content_Types].xml',ct)]:parts[n]=data(d)
    app=parse(parts["docProps/app.xml"])
    for item in app:
        field=E.QName(item).localname
        if field in ("Slides","Notes"):item.text=str(len(slides))
        if field=="PresentationFormat":item.text="Widescreen"
    parts["docProps/app.xml"]=data(app)
    core=parse(parts["docProps/core.xml"])
    for item in core:
        field=E.QName(item).localname
        if field=="title":item.text=title
        if field in ("creator","lastModifiedBy"):item.text="曦源项目组"
    parts["docProps/core.xml"]=data(core)
    with ZipFile(path,"w",ZIP_DEFLATED) as z:
        for n,d in parts.items():z.writestr(n,d)
