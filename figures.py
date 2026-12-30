"""Journal figures in vector PDF. Run once before compiling the manuscript."""
import csv
import math
from pathlib import Path

import reportlab
from reportlab.lib.colors import HexColor as rgb
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"figures"
OUT.mkdir(exist_ok=True)
for key, font in (("R","Vera"), ("B","VeraBd"), ("I","VeraIt"), ("BI","VeraBI")):
    pdfmetrics.registerFont(TTFont(key, str(Path(reportlab.__file__).parent/"fonts"/(font+".ttf"))))
INK, GREY, LIGHT = "#152635", "#3E5364", "#D1DADF"
TEAL, BLUE, RED = "#007367", "#284BA3", "#B04316"
PALETTE = (BLUE, TEAL, RED)


def read(name):
    with (ROOT/"data"/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def make(name, w, h):
    c = Canvas(str(OUT/(name+".pdf")), pagesize=(w,h), invariant=1, pageCompression=1,
               initialFontName="R")
    c.setTitle(name)
    c.setAuthor("Magic")
    c.setLineCap(1)
    c.setLineJoin(1)
    return c


def label(c,x,y,s,font="R",size=7.5,col=INK,align="c",tilt=0):
    c.saveState()
    c.translate(x,y)
    c.rotate(tilt)
    c.setFillColor(rgb(col))
    c.setFont(font,size)
    {"c":c.drawCentredString,"r":c.drawRightString,"l":c.drawString}[align](0,0,str(s))
    c.restoreState()


def path(c, xy, col=INK, w=.8, fill=None, dash=()):
    c.setDash(dash)
    c.setStrokeColor(rgb(col))
    c.setLineWidth(w)
    p = c.beginPath()
    p.moveTo(*xy[0])
    for pt in xy[1:]:
        p.lineTo(*pt)
    if fill:
        p.close()
        c.setFillColor(rgb(fill))
    c.drawPath(p,stroke=1,fill=int(bool(fill)))
    c.setDash()


def line(c,x1,y1,x2,y2,col=INK,w=.7,dash=()):
    path(c,[(x1,y1),(x2,y2)],col,w,dash=dash)


def mark(c,x,y,col,i,r=2.4):
    c.setStrokeColor(rgb(col))
    c.setFillColor(rgb("#FFFFFF"))
    c.setLineWidth(1.1)
    if i==0:
        c.rect(x-r,y-r,2*r,2*r,stroke=1,fill=1)
    elif i==1:
        c.circle(x,y,r,stroke=1,fill=1)
    else:
        path(c,[(x-r*1.12,y),(x,y-r*1.23),(x+r*1.12,y),(x,y+r*1.23)],col,.8,col)


def legend(c,x,y,col,marker,s,num=None):
    line(c,x-7,y,x+7,y,col,1)
    mark(c,x,y,col,marker,2.1)
    label(c,x+10,y-2.5,s,"I" if num is not None else "R",7.8,INK,"l")
    if num is not None:
        label(c,x+17,y-4,num,"R",6.0,INK,"l")


def axes(c,box,lo,hi,ticks,xlabel,ytick=True,dense=False,labh=23):
    a,b,d,e=box
    xf=lambda v:a+(v-lo)/(hi-lo)*(d-a)
    yf=lambda v:b+v*(e-b)
    for v in ([0,.25,.5,.75,1] if dense else [0,.5,1]):
        line(c,a,yf(v),d,yf(v),LIGHT,.5)
        if ytick:
            label(c,a-4,yf(v)-2.5,"%g"%v,"R",7.1,GREY,"r")
    for v in ticks:
        line(c,xf(v),b,xf(v),b-2.4,GREY,.55)
        label(c,xf(v),b-10.8,("%g"%v).replace("-","−"),"R",7.2,GREY)
    line(c,a,b,d,b,GREY,.5)
    line(c,a,b,a,e,GREY,.5)
    label(c,(a+d)/2,b-labh,xlabel,"R",8)
    return xf,yf


def wilson(v,n,z=1.95996398454):
    p = v/n
    mid = (p+z*z/(2*n))/(1+z*z/n)
    span = z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/(1+z*z/n)
    return mid-span,mid+span


def points(c,x,y,rows,abscissa,key,col,i,size,connect=True,dash=(),errors=True):
    series = [(x(abscissa(row)),y(int(row[key])/int(row["samples"]))) for row in rows]
    if connect:
        path(c,series,col,1.05,dash=dash)
    for (a,b),row in zip(series,rows):
        low,high = wilson(int(row[key]),int(row["samples"]))
        mark(c,a,b,col,i,size)
        if errors:
            line(c,a,y(low),a,y(high),col,.65)
            for z in (low,high):
                line(c,a-1.1,y(z),a+1.1,y(z),col,.55)


def extraction():
    c=make("extraction",246,210)
    label(c,1,200,"(a)","B",8.1,align="l")
    # Three Pauli words and the x=y section of the stabilizer octahedron.
    for j,tag in enumerate("abcdef"):
        a=26+j*15.6
        if j<3:
            c.setFillColor(rgb("#E8F4F2"))
            c.rect(a-6,149,12,41,fill=1,stroke=0)
        label(c,a,193,tag,"I",8.2)
    for i,word in enumerate(("XXIXII","YIXIXI","IYYIIX")):
        h=180-13*i
        label(c,10,h,"PQR"[i],"BI",8.7)
        for j,axis in enumerate(word):
            label(c,26+j*15.6,h,axis,"B" if axis!="I" else "R",8.2,
                  {"X":TEAL,"Y":RED,"I":GREY}[axis])
    line(c,6,190,113,190,LIGHT,.6)
    line(c,120,146,120,205,LIGHT,.55)
    x0,y0,dx,dy=176,177,39,27
    path(c,[(x0-dx,y0),(x0,y0+dy),(x0+dx,y0),(x0,y0-dy)],"#758FA3",.64,"#EAF0F4")
    line(c,x0-dx-3,y0,x0+dx+4,y0,GREY,.45)
    line(c,x0,y0-dy-2,x0,y0+dy+2,GREY,.45)
    label(c,x0-8,201,"z","I",8)
    label(c,x0+dx+6,y0-2.3,"x=y","I",7.7,align="l")
    label(c,x0-17,y0+3,"free","R",6.9,GREY)
    off=2**-1.5
    a=x0+2*dx*off
    line(c,a,y0-dy*off,a,y0+dy*off,TEAL,.7,(1,1.3))
    for s,t in ((1,"+"),(-1,"−")):
        b=y0+s*dy*off
        mark(c,a,b,RED,2,2.05)
        label(c,a+7,b-2.5,t,"B",7.7,RED)
    mark(c,a,y0,TEAL,1,1.8)
    label(c,1,131,"(b)","B",8.1,align="l")
    legend(c,53,134,BLUE,0,"T",0)
    legend(c,115,134,TEAL,1,"M",0)
    legend(c,181,134,RED,2,"W",1)
    rows=[a for a in read("global.csv") if a["k"]=="64"]
    x,y=axes(c,(33,24,240,119),32,41,range(32,42),"Erased qubits, e")
    label(c,7.4,71.5,"Success probability","R",7.6,tilt=90)
    line(c,x(38),y(0),x(38),y(1),"#A9BAC4",.75,(1.4,2))
    for i,key in enumerate(("exact","mixed","constructive_one")):
        points(c,x,y,rows,lambda d:int(d["e"]),key,PALETTE[i],i,(2.6,2.1,1.6)[i])
    a=next(a for a in rows if a["e"]=="38")
    for key,pos,col in (("constructive_one",.808,RED),("mixed",.426,TEAL)):
        real=int(a[key])/int(a["samples"])
        b=y(pos)
        path(c,[(x(38)-1.6,y(real)+(-4 if pos<real else 4)),(x(38)-7,b),(x(38)-12,b)],col,.61)
        label(c,x(38)-14,b-2.6,f"{real*100:.2f}%","B",7.3,col,"r")
    c.save()


def collapse():
    c=make("scaling",510,138)
    data=read("global.csv")
    tri=read("global_window.csv")
    label(c,7.7,75,"Probability","R",8.5,tilt=90)
    captions=("Pure T","Any magic","Triangle")
    xlabels=("r − 0.5 log k","r − log(2k)","r − 2 log k")
    for i,key in enumerate(("exact","mixed","triangles")):
        ax=33+i*165
        lo,hi,xt=((-4.35,4.35,[-4,-2,0,2,4]) if i<2 else (-.4,3.4,[0,1,2,3]))
        label(c,ax-3,126,"("+"abc"[i]+")","B",8.8,align="l")
        label(c,ax+71,126,captions[i],"B",8.8)
        x,y=axes(c,(ax,27,ax+142,116),lo,hi,xt,xlabels[i],True,False,24)
        def law(z):
            return 1-math.exp(-[1.,1.,64/6][i]*2**(-[2.,1.,3.][i]*z))
        ts=[lo+(hi-lo)*j/240 for j in range(241)]
        path(c,[(x(z),y(law(z))) for z in ts],INK,1)
        for j,k in enumerate((16,64,256)):
            shift=[math.log2(k)/2,math.log2(2*k),2*math.log2(k)][i]
            rows=[d for d in (data if i!=2 else tri)
                  if int(d["k"])==k and lo<=int(d["r"])-shift<=hi]
            points(c,x,y,rows,lambda d:int(d["r"])-shift,key,PALETTE[j],j,
                   [3.1,2.45,1.8][j],connect=False)
        if i==0:
            for j,k in enumerate((16,64,256)):
                mark(c,ax+8,65-12*j,PALETTE[j],j,2.1)
                label(c,ax+15,62-12*j,f"k={k}","R",7.5,align="l")
    c.save()


def chains():
    c=make("joining",246,179)
    h=lambda i:33+206*i/3
    for i in range(3):
        line(c,h(i)+2,171,h(i+1)-2,171,INK,1.6)
    label(c,23,168.5,"t < 0","I",7,align="r")
    label(c,23,150,"t ≥ 0","I",7,align="r")
    for j in (1,2):
        line(c,h(j),169,h(j),159,RED,.78,(1,1.65))
        mark(c,h(j),171,RED,1,1.95)
    for a,b,t,fg,bg in ((0,1.03125,"Left",TEAL,"#E3F2EF"),
                        (1.03125,1.96875,"Erased",GREY,"#E9EDF0"),
                        (1.96875,3,"Right",TEAL,"#E3F2EF")):
        c.setFillColor(rgb(bg))
        c.rect(h(a)+.55,146,h(b)-h(a)-1.1,13,fill=1,stroke=0)
        label(c,(h(a)+h(b))/2,150,t,"B",7.3,fg)
    for i,n in enumerate((48,96,192)):
        mark(c,52+64*i,134,PALETTE[i],i,2.)
        label(c,58+64*i,131.5,"n="+str(n),"R",7.7,align="l")
    x,y=axes(c,(33,25,239,121),0,2,[0,.5,1,1.5,2],"Layers after joining, t/n")
    label(c,7.3,72.8,"Success probability","R",7.5,tilt=90)
    data=read("joining_window.csv")
    for i,n in enumerate((48,96,192)):
        rows=[a for a in data if int(a["n"])==n]
        for key,dash in (("constructive_one",()),("mixed",(2.2,2.2))):
            points(c,x,y,rows,lambda d:int(d["t"])/n,key,PALETTE[i],i,
                   (2.35,2.,1.65)[i],dash=dash)
    line(c,46,71,60,71,INK,1)
    label(c,63,68.5,"W","I",7.8,align="l")
    label(c,71,67,1,"R",6.,align="l")
    line(c,46,55,60,55,INK,1,(2.,2.))
    label(c,63,52.5,"M","I",7.8,align="l")
    label(c,70,51,0,"R",6.,align="l")
    c.save()


if __name__=="__main__":
    extraction()
    collapse()
    chains()

