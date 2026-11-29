"""Publication-sized vector composites from saved clinical inference.

The geometry is code-native and editable. No learned field or clinical pixel is
generated, retouched, rescaled per panel, or replaced by an illustration.
"""
from pathlib import Path
import json, re, sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch, FancyBboxPatch
from matplotlib.colors import to_rgb, LinearSegmentedColormap
from matplotlib import patheffects

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'figure_refs'/'scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment

DATA=np.load(ROOT/'art'/'fields.npz')
RGB={i:np.array(Image.open(ROOT/'art'/f'f{i}.png')) for i in (20,21)}
assert all(np.isfinite(DATA[k]).all() for k in DATA.files)
assert np.allclose(DATA['observed_flow']-DATA['camera_flow'],DATA['tissue_flow'],atol=.02)
INK='#173345'; TEAL='#267F86'; PALE='#EAF3F3'; EDGE='#B8C9CF'
SOFT='#F5F8F9'; FEATURE='#ADC6CE'; DEEP='#345A6D'
plt.rcParams.update({'font.family':'Arial','font.size':8,'pdf.fonttype':42,
                    'svg.fonttype':'none','svg.hashsalt':'egorecon-nov21',
                    'axes.linewidth':.65,'text.color':INK})
CMAP=LinearSegmentedColormap.from_list('ink_teal',['#F4F7F7','#80B3B4','#173345'])
W=7.2

def canvas(h):
    global fig,ax,H,labels
    H=h; labels=[]
    fig=plt.figure(figsize=(W,H),facecolor='white')
    ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0),label='vector-scaffold')
    ax.axis('off')

def text(x,y,s,size=8,weight='normal',ha='left',color=INK):
    t=ax.text(x,y,s,fontsize=size,ha=ha,va='center',color=color,
              weight=weight,linespacing=1.20,zorder=20)
    t.set_gid('label-'+str(len(labels)+1));labels.append(t)
    return t

def box(x,y,w,h,fill=SOFT,edge=EDGE,r=.045,lw=.65,zorder=3):
    p=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',
                    facecolor=fill,edgecolor=edge,linewidth=lw,zorder=zorder)
    ax.add_patch(p);return p

def arrow(x,y,X,Y,color=INK,lw=.85,via=None):
    if via:
        pts=[(x,y)]+via+[(X,Y)]
        for p,q in zip(pts[:-2],pts[1:-1]):
            ax.plot([p[0],q[0]],[p[1],q[1]],color=color,lw=lw,zorder=4)
        x,y=pts[-2]
    ax.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',
                mutation_scale=7.5,color=color,lw=lw,zorder=4,shrinkA=0,shrinkB=0))

def dot(x,y):ax.plot(x,y,'o',ms=2.4,color=INK,zorder=5)

def line(x,y,X,Y,color=EDGE,lw=.65):
    ax.plot([x,X],[y,Y],color=color,lw=lw,zorder=3)

def volume(x,y,w,h,d=.075,fill=FEATURE,grid=False):
    c=np.array(to_rgb(fill));dark=tuple(c*.72);light=tuple(.65+.35*c)
    ax.add_patch(Polygon([(x,y),(x+d,y-d*.55),(x+w+d,y-d*.55),(x+w,y)],
                         fc=light,ec=dark,lw=.65,zorder=5))
    ax.add_patch(Polygon([(x+w,y),(x+w+d,y-d*.55),(x+w+d,y+h-d*.55),(x+w,y+h)],
                         fc=dark,ec=dark,lw=.65,zorder=5))
    ax.add_patch(Rectangle((x,y),w,h,fc=fill,ec=dark,lw=.65,zorder=6))
    if grid:
        for p in (1/3,2/3):
            ax.plot([x+w*p]*2,[y,y+h],color=light,lw=.4,zorder=7)
            ax.plot([x,x+w],[y+h*p]*2,color=light,lw=.4,zorder=7)

def pyramid(x,y,s=1):
    for i,(w,h,d) in enumerate([(.26,.50,.07),(.21,.38,.09),(.15,.27,.11),(.10,.19,.13)]):
        volume(x+i*.31*s,y-h*s/2,w*s,h*s,d*s,grid=True)

def stack(x,y,w=.34,h=.35,fill=FEATURE):
    for i in (2,1,0):volume(x+i*.055,y-i*.035,w,h,.055,fill)

def panel(x,y,w,h,label):
    a=fig.add_axes([x/W,1-(y+h)/H,w/W,h/H],label=label)
    a.axis('off');return a

def photo(x,y,w,i=20,field=None,label='photo'):
    a=panel(x,y,w,w*.8,label)
    a.imshow(RGB[i],interpolation='nearest')
    if field is not None:
        xx,yy=np.meshgrid(np.arange(32,306,43),np.arange(28,233,40))
        q=a.quiver(xx,yy,field[0,yy,xx]*8,field[1,yy,xx]*8,
                   color='#D6FFFF',angles='xy',scale_units='xy',scale=1,
                   width=.0057,headwidth=3.4,headlength=4,minlength=0,pivot='tail')
        q.set_path_effects([patheffects.withStroke(linewidth=.7,foreground=INK)])
    a.set(xlim=(-.5,319.5),ylim=(255.5,-.5))
    return a

def fieldmap(x,y,w,h,data,lo,hi,label):
    a=panel(x,y,w,h,label)
    a.imshow(np.squeeze(data),cmap=CMAP,vmin=lo,vmax=hi,interpolation='nearest',aspect='auto')
    return a

def save(name,groups):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,axes=[a for g in groups for a in g],
        row_groups=[{'id':'row'+str(i),'panels':[a.get_label() for a in g]} for i,g in enumerate(groups)],
        column_groups=[],json_out=ROOT/f'{name}.alignment.json',strict=True)
    for ext in ('svg','pdf'):fig.savefig(ROOT/f'{name}.{ext}',facecolor='white')
    fig.savefig(ROOT/f'{name}.png',dpi=300,facecolor='white')
    fig.savefig(ROOT/f'{name}.tiff',dpi=600,facecolor='white',pil_kwargs={'compression':'tiff_lzw'})
    p=ROOT/f'{name}.svg';s=p.read_text(encoding='utf8')
    s=re.sub(r'<!DOCTYPE[^>]*>','',s,flags=re.S)
    s=re.sub(r'(font-size:\s*[0-9.]+)px',r'\1',s)
    p.write_text(s,encoding='utf8')
    renderer=fig.canvas.get_renderer();manifest=[]
    for t in labels:
        bb=t.get_window_extent(renderer)
        manifest.append({'id':t.get_gid(),'text':t.get_text(),
            'bbox_pt':[round(v*72/fig.dpi,3) for v in [bb.x0,fig.bbox.height-bb.y1,bb.width,bb.height]],
            'font_size_pt':t.get_fontsize(),'font_family':'Arial'})
    (ROOT/f'{name}.text-manifest.json').write_text(json.dumps({'canvas_pt':[W*72,H*72],'labels':manifest},indent=2),encoding='utf8')
    plt.close(fig)


# Figure 2: implementation. Image-plane residual and predicted world-coordinate
# displacement remain separate outputs with separate computation branches.
canvas(3.52)
text(.13,.16,'EgoRecon-XL',10,'bold')
text(7.07,.16,'Separate image motion using camera geometry',8.5,ha='right')
box(.12,.41,2.35,2.64,fill=SOFT)
text(.25,.57,'a  Learn shared clip features',8.4,'bold')
box(.32,.85,.50,.40,fill=PALE,r=.02)
photo(.26,.92,.50,label='encoder-input')
text(.53,1.52,'RGB clip',7.5,ha='center')
arrow(.82,1.13,.98,1.13)
pyramid(1.00,1.13,.72)
text(1.47,1.52,'Swin encoder',7.5,ha='center')
arrow(1.93,1.13,.72,1.86,via=[(2.23,1.13),(2.23,1.72),(.72,1.72)])
stack(.35,1.98,.65,.39)
stack(1.50,1.98,.65,.39)
text(.675,2.17,'Spatial',8,'bold',ha='center')
text(1.875,2.17,'Temporal',8,'bold',ha='center')
arrow(1.17,2.17,1.44,2.17)
text(.68,2.55,'4 blocks',7.5,ha='center')
text(1.83,2.55,'8 blocks',7.5,ha='center')
text(1.30,2.81,'Clip-wide attention',8,'bold',ha='center')
text(1.30,2.97,'Volumes denote feature tensors',7.5,ha='center')
arrow(2.30,2.17,2.70,2.17)
line(2.70,.985,2.70,2.925,INK,.85)
dot(2.70,2.17)
text(2.93,.49,'b  Geometry-guided 2D separation',8.4,'bold')
for y,label in [(.76,'Pose'),(1.66,'Dense'),(2.70,'Pair graph')]:
    volume(2.93,y,.78,.45,.065,DEEP)
    text(3.32,y+.225,label,8.2,'bold',ha='center',color='white')
    arrow(2.70,y+.225,2.87,y+.225)
    arrow(3.80,y+.225,4.02,y+.225)
box(4.04,.76,1.12,.45,fill=PALE)
text(4.60,.92,'Pose refinement',7.5,'bold',ha='center')
text(4.60,1.09,'2 GN steps',7.5,ha='center')
arrow(5.18,.985,5.62,.985)
box(5.64,.76,1.44,.45,fill=PALE,edge=TEAL)
text(6.36,.92,'Camera flow',8.2,'bold',ha='center',color=TEAL)
text(6.36,1.09,'Project depth + pose',7.5,ha='center')
box(4.04,1.54,1.12,.85,fill='white')
depth=fieldmap(4.10,1.60,.46,.368,DATA['depth'],20,120,'predicted-depth')
weight=fieldmap(4.65,1.60,.46,.368,DATA['weights'],0,1,'predicted-weight')
text(4.33,2.10,'Depth',7.5,ha='center')
text(4.88,2.10,'Solver w',7.5,ha='center')
text(4.60,2.28,'Total image flow',7.5,'bold',ha='center')
arrow(4.60,1.52,4.60,1.23)
text(4.75,1.38,'D, F, w',7.5)
arrow(5.18,1.97,5.62,1.97)
arrow(6.36,1.23,6.36,1.64,TEAL)
box(5.64,1.66,1.44,.62,fill=PALE,edge=TEAL)
text(6.36,1.84,'2D residual',8.2,'bold',ha='center',color=TEAL)
text(6.36,2.04,'Total − camera flow',7.5,ha='center')
text(6.36,2.20,'Image coordinates (px)',7.5,ha='center')
text(2.93,2.56,'c  3D motion',8.4,'bold')
arrow(3.32,2.13,4.60,2.68,via=[(3.32,2.43),(4.60,2.43)])
text(4.83,2.55,'Blend weights + 3D residual',7.5)
box(4.04,2.70,1.12,.45,fill=PALE)
text(4.60,2.86,'Node blending',7.5,'bold',ha='center')
text(4.60,3.04,'+ 3D residual',7.5,ha='center')
arrow(5.18,2.925,5.62,2.925)
box(5.64,2.70,1.44,.45,fill=PALE,edge=TEAL)
text(6.36,2.86,'3D displacement',8.2,'bold',ha='center',color=TEAL)
text(6.36,3.04,'Source-camera axes (mm)',7.1,ha='center')
text(3.32,3.28,'32 pair displacements',7.1,ha='center')
text(.13,3.43,'Clinical depth and solver-weight insets use assumed intrinsics; the pairwise 3D head predicts source-camera displacements directly.',7.4)
save('architecture',[[depth,weight]])

