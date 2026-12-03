"""Draw the bilingual Neural Atlas workflow in editable SVG and check its geometry."""
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import math
import os
import xml.etree.ElementTree as ET

from PIL import ImageFont

HERE=Path(__file__).resolve().parent
SVG='http://www.w3.org/2000/svg'
ET.register_namespace('',SVG)
W,H=680,506
INK='#000000'
FONT='Arial, Helvetica, Liberation Sans, sans-serif'
COPY={
    'fr':{
        'alt':'Protocole Neural Atlas en huit étapes. Une vérification contradictoire sur les données de développement peut ramener de l’étape 7 à l’hypothèse de l’étape 4.',
        'feedback':'Retour possible à l’hypothèse si les contrôles sur données de développement contredisent la prédiction.',
        'inputs':[
            ('Projet scientifique','Poids, corpus, objectif et budget'),
            ('Protocole des agents','Instructions et critères de décision'),
            ('Qualification du laboratoire','Installation, RTD et intégration')],
        'stages':[
            ('Établir la référence','Reproduire les sorties du modèle.'),
            ('Cartographier le réseau','Repérer modules, canaux et activations.'),
            ('Mesurer les représentations','Comparer les mêmes sites et les mêmes entrées.'),
            ('Formuler une hypothèse','Préciser l’effet attendu sur les sorties.'),
            ('Tester par intervention','Ablation et substitution contrôlées.'),
            ('Choisir une transformation','Élaguer ou factoriser un candidat.'),
            ('Vérifier le candidat','Fidélité, annotations, latence et mémoire.'),
            ('Transmettre les résultats','Documenter les limites et la reprise.')],
        'instrument':'Instruments de mesure',
        'families':[
            ('Activité et attribution','PyTorch, NNsight, TorchLens, Captum'),
            ('Géométrie des représentations','CKA, NetRep, Holonomy Lib'),
            ('Homologie persistante','Ripser.py, giotto-ph, Persim'),
            ('Topologie des représentations','RTD, RTD-AE'),
            ('Poids et factorisation','Neural Persistence, DGP, SVD, TensorLy'),
            ('Exploration des graphes','ChannelExplorer, Graphology, Sigma.js')],
        'services':('Services du laboratoire','Pulsar, Jupyter et Context7','Moteurs topologiques sur CPU et Metal'),
        'report':('Restitution','Atlas HTML, cartes et graphes','Mesures et interventions liées aux preuves'),
        'trail':('Traçabilité des huit étapes','Identifiants des cas, commandes, décisions et essais écartés.','Configurations, résultats et empreintes SHA-256 des fichiers.')},
    'en':{
        'alt':'Eight stages of the Neural Atlas protocol. A contradictory development result can lead from verification at stage 7 back to the hypothesis at stage 4.',
        'feedback':'The hypothesis may be revisited if a check on development data contradicts its prediction.',
        'inputs':[
            ('Research project','Weights, corpus, objective and budget'),
            ('Agent protocol','Instructions and decision criteria'),
            ('Laboratory qualification','Installation, RTD and integration')],
        'stages':[
            ('Establish the baseline','Reproduce the model outputs.'),
            ('Map the network','Identify modules, channels and activations.'),
            ('Measure representations','Compare the same sites on the same inputs.'),
            ('Formulate a hypothesis','Specify the expected change in output.'),
            ('Test by intervention','Controlled ablation and activation patching.'),
            ('Select a transformation','Prune or factorize a candidate.'),
            ('Verify the candidate','Fidelity, annotations, latency and memory.'),
            ('Report the results','Record limitations and resumption details.')],
        'instrument':'Measurement instruments',
        'families':[
            ('Activity and attribution','PyTorch, NNsight, TorchLens, Captum'),
            ('Representational geometry','CKA, NetRep, Holonomy Lib'),
            ('Persistent homology','Ripser.py, giotto-ph, Persim'),
            ('Representation topology','RTD, RTD-AE'),
            ('Weights and factorization','Neural Persistence, DGP, SVD, TensorLy'),
            ('Graph exploration','ChannelExplorer, Graphology, Sigma.js')],
        'services':('Laboratory services','Pulsar, Jupyter and Context7','Topological computations on CPU and Metal'),
        'report':('Presentation','HTML atlas, maps and graphs','Measurements and interventions linked to evidence'),
        'trail':('Traceability across all stages','Case identifiers, commands, decisions and rejected experiments.','Configurations, results and SHA-256 file digests.')}
}

def sub(parent,name,**attrs):
    return ET.SubElement(parent,'{'+SVG+'}'+name,{k.replace('_','-'):str(v) for k,v in attrs.items()})

def measurement_fonts():
    candidates=[
        ('Arial.ttf','Arial Bold.ttf'),
        ('LiberationSans-Regular.ttf','LiberationSans-Bold.ttf'),
        ('DejaVuSans.ttf','DejaVuSans-Bold.ttf')]
    roots=[Path('.')]+[Path(p) for p in os.environ.get('FIGURE_FONT_PATH','').split(os.pathsep) if p]
    for regular,bold in candidates:
        for folder in roots:
            try:
                pair=[str(folder/f) if folder!=Path('.') else f for f in (regular,bold)]
                for f in pair:ImageFont.truetype(f,50)
                return pair
            except OSError:pass
    raise RuntimeError('Install Arial or Liberation Sans, or provide FIGURE_FONT_PATH.')

@dataclass(frozen=True)
class Rect:
    x:float
    y:float
    w:float
    h:float
    @property
    def right(self):return self.x+self.w
    @property
    def bottom(self):return self.y+self.h
    def overlaps(self,b,margin=0):
        return min(self.right,b.right)-max(self.x,b.x)>margin and min(self.bottom,b.bottom)-max(self.y,b.y)>margin

class Drawing:
    def __init__(self,lang):
        self.lang=lang
        self.copy=COPY[lang]
        self.fonts=measurement_fonts()
        self.dimensions={}
        self.texts=[]
        self.edges=[]
        self.root=ET.Element('{'+SVG+'}svg',{'viewBox':f'0 0 {W} {H}','width':str(W),'height':str(H),'lang':lang,'role':'img','aria-labelledby':'description'})
        sub(self.root,'desc',id='description').text=self.copy['alt']
        sub(self.root,'rect',x=0,y=0,width=W,height=H,fill='white')
        self.lines=sub(self.root,'g',fill='none',stroke=INK,stroke_width=1.05,stroke_linecap='square',stroke_linejoin='miter')
        self.nodes=sub(self.root,'g',fill='white',stroke=INK,stroke_width=1.05)
        self.type=sub(self.root,'g',fill=INK,font_family=FONT)
        self.heads=sub(self.root,'g',fill=INK)
        self.fm={}
    def box(self,name,x,y,w,h):
        self.dimensions[name]=Rect(x,y,w,h)
        sub(self.nodes,'rect',id=name,x=x,y=y,width=w,height=h)
        return self.dimensions[name]
    def label(self,owner,text,x,y,size,*,bold=False,center=False):
        key=(bool(bold),size)
        if key not in self.fm:self.fm[key]=ImageFont.truetype(self.fonts[int(bold)],int(size*10))
        font=self.fm[key]
        anchor='ms' if center else 'ls'
        l,t,r,b=(v/10 for v in font.getbbox(text,anchor=anchor))
        bounds=Rect(x+l,y+t,r-l,b-t)
        box=self.dimensions[owner]
        if not (box.x+2<=bounds.x and box.y+1<=bounds.y and bounds.right<=box.right-2 and bounds.bottom<=box.bottom-1):
            raise ValueError(f'Text outside {owner}: {text} ({bounds})')
        self.texts.append((text,bounds))
        sub(self.type,'text',x=x,y=y,font_size=size,font_weight='bold' if bold else 'normal',text_anchor='middle' if center else 'start').text=text
    def line(self,points,*,arrow=False,conditional=False,edge_id=None):
        for a,b in zip(points,points[1:]):
            if a[0]!=b[0] and a[1]!=b[1]:raise ValueError('Non-orthogonal connector')
            self.edges.append((a,b))
        attrs={}
        if conditional:attrs.update(stroke_dasharray='3 2.8',stroke_linecap='butt')
        if edge_id:attrs['id']=edge_id
        sub(self.lines,'polyline',points=' '.join(f'{x},{y}' for x,y in points),**attrs)
        if arrow:
            x,y=points[-1]
            u,v=points[-2]
            length=math.hypot(x-u,y-v)
            dx,dy=(x-u)/length,(y-v)/length
            if length<7:raise ValueError('Short arrow shaft')
            backx,backy=x-6.2*dx,y-6.2*dy
            pts=[(x,y),(backx-2.7*dy,backy+2.7*dx),(backx+2.7*dy,backy-2.7*dx)]
            sub(self.heads,'polygon',points=' '.join(f'{a:.2f},{b:.2f}' for a,b in pts))
    def rule(self,x1,y1,x2,y2):
        sub(self.nodes,'line',x1=x1,y1=y1,x2=x2,y2=y2,stroke_width=.75)
    def validate(self):
        for (a,ra),(b,rb) in combinations(self.texts,2):
            assert not ra.overlaps(rb),f'Text collision: {a} / {b}'
        for a,b in combinations(self.dimensions.values(),2):assert not a.overlaps(b)
        for (x1,y1),(x2,y2) in self.edges:
            for name,b in self.dimensions.items():
                if x1==x2:
                    crosses=b.x<x1<b.right and max(min(y1,y2),b.y)<min(max(y1,y2),b.bottom)
                else:
                    crosses=b.y<y1<b.bottom and max(min(x1,x2),b.x)<min(max(x1,x2),b.right)
                assert not crosses,f'Connector crosses {name}'
        for b in self.dimensions.values():
            assert .5<=b.x and .5<=b.y and b.right<=W-.5 and b.bottom<=H-.5
    def draw(self):
        c=self.copy
        xleft,leftw=29,284
        xright,rightw=353,326
        top,pitch,height=65,48.5,35
        mid=xleft+leftw/2
        for i,(name,detail) in enumerate(c['inputs']):
            x=[1,231,461][i];key='input-'+str(i+1)
            self.box(key,x,1,218,37)
            self.label(key,name,x+109,15.8,14.4,bold=True,center=True)
            self.label(key,detail,x+109,30.5,11.9,center=True)
            self.line([(x+109,38),(x+109,50.5)])
        self.line([(110,50.5),(570,50.5)])
        self.line([(mid,50.5),(mid,top)],arrow=True)
        for i,(name,detail) in enumerate(c['stages']):
            y=top+pitch*i;key='stage-'+str(i+1)
            self.box(key,xleft,y,leftw,height)
            self.label(key,f'{i+1}. {name}',xleft+9,y+15,14.6,bold=True)
            self.label(key,detail,xleft+9,y+28.6,11.8)
            if i:self.line([(mid,y-pitch+height),(mid,y)],arrow=True)
        # One grouped bank of instruments feeds the measurement stage.
        key='instruments';self.box(key,xright,65,rightw,218)
        self.label(key,c['instrument'],xright+12,82.5,15,bold=True)
        self.rule(xright,90,xright+rightw,90)
        for i,(name,tools) in enumerate(c['families']):
            y=104+i*31
            self.label(key,name,xright+12,y,12.7,bold=True)
            self.label(key,tools,xright+12,y+13,11.8)
        y3=top+2*pitch+height/2
        self.line([(xright,y3),(xleft+leftw,y3)],arrow=True)
        # Services support measurement. The atlas and evidence form the end product.
        for key,y,h in [('services',310,59),('report',384.5,55)]:
            self.box(key,xright,y,rightw,h)
            name,one,two=c[key]
            self.label(key,name,xright+12,y+16,14.6,bold=True)
            self.label(key,one,xright+12,y+31,11.9)
            self.label(key,two,xright+12,y+45,11.9)
        self.line([(xright+rightw/2,310),(xright+rightw/2,283)],arrow=True)
        y8=top+7*pitch+height/2
        self.line([(xleft+leftw,y8),(xright,y8)],arrow=True)
        # Development checks can send the investigation back to its hypothesis.
        y4=top+3*pitch+height/2
        y7=top+6*pitch+height/2
        self.line([(xleft,y7),(19,y7),(19,y4),(xleft,y4)],arrow=True,
                  conditional=True,edge_id='feedback-7-to-4')
        # A bracket spans the workflow; only the eight stages belong to its scope.
        self.line([(23,top),(8,top),(8,top+7*pitch+height),(23,top+7*pitch+height)])
        self.line([(8,top+7*pitch+height),(8,466),(xleft,466)])
        key='provenance';self.box(key,xleft,449,W-xleft-1,35)
        self.rule(240,449,240,484)
        self.label(key,c['trail'][0],xleft+9,472.4,14.1,bold=True)
        self.label(key,c['trail'][1],251,463.4,11.8)
        self.label(key,c['trail'][2],251,477.2,11.8)
        self.line([(xleft,497),(65,497)],arrow=True,conditional=True,edge_id='feedback-key')
        self.dimensions['legend-text']=Rect(68,487,W-69,18.5)
        self.label('legend-text',c['feedback'],73,501,11.8)
        self.validate()
        feedback=self.lines.find("{"+SVG+"}polyline[@id='feedback-7-to-4']")
        assert feedback is not None
        points=[tuple(map(float,p.split(','))) for p in feedback.get('points').split()]
        assert points[0]==(xleft,y7) and points[-1]==(xleft,y4)
        assert points[1][0]==points[2][0]==19 and points[1][1]>points[2][1]
        assert feedback.get('stroke-dasharray')=='3 2.8'
        ET.indent(self.root,'  ')
        dest=HERE/f'neural-atlas-{self.lang}.svg'
        ET.ElementTree(self.root).write(dest,encoding='utf-8',xml_declaration=True)
        box_count = len(self.nodes.findall('{'+SVG+'}rect'))
        print(f'{dest.name}: {box_count} boxes, {len(self.texts)} labels, {len(self.edges)} orthogonal segments; verified.')
def preview():
    import io
    import subprocess
    from PIL import Image
    panels=[]
    for lang in ('fr','en'):
        svg=HERE/f'neural-atlas-{lang}.svg'
        data=subprocess.check_output(['rsvg-convert','--width','1156',str(svg)])
        with Image.open(io.BytesIO(data)) as im:
            panels.append(im.convert('RGB'))
    gutter=28
    output=Image.new('RGB',(panels[0].width+panels[1].width+gutter,panels[0].height),'white')
    output.paste(panels[0],(0,0))
    output.paste(panels[1],(panels[0].width+gutter,0))
    output.save(HERE/'atlas-bilingual-feedback.png',optimize=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true',help='Render a side-by-side PNG with librsvg after validating the vectors.')
    args=parser.parse_args()
    for lang in ('fr','en'):Drawing(lang).draw()
    if args.preview:preview()
