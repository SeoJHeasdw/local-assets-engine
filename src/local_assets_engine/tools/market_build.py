"""Deterministic authored meshes. Blender +Z up/+Y front; Unity +Y up/+Z front.

Each moving part keeps its own origin, all assets share named material roles, and
all measurements belong to the engine stage that invokes this module.
"""
from __future__ import annotations
import argparse
import json
import math
import random
from pathlib import Path

import bpy
from mathutils import Matrix, Vector
from . import progress_line

PALETTE = {
    'Oak': ('976439', .72, 0), 'OakLight': ('c28c50', .68, 0),
    'OakDark': ('51372d', .8, 0), 'Brass': ('d9ac61', .38, .55),
    'Jade': ('469286', .35, 0), 'Coral': ('cf796b', .6, 0),
    'Indigo': ('343b61', .76, 0), 'Cream': ('f3dfb4', .72, 0),
    'Ink': ('252a39', .56, 0), 'Paper': ('f6d18b', .75, 0),
    'Tint': ('ffffff', .75, 0), 'FurTint': ('ffffff', .8, 0),
    'Stone': ('819496', .85, 0), 'Leaf': ('507d67', .8, 0),
}
MATS = {}
PARTS = []
TEXTURE_DIR = None

def rgb(h):
    return tuple(int(h[i:i+2],16)/255 for i in (0,2,4))

def material(name):
    if name in MATS: return MATS[name]
    color,rough,metal=PALETTE[name]
    m=bpy.data.materials.new('M_'+name); m.use_nodes=True
    p=m.node_tree.nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value=(*rgb(color),1)
    p.inputs['Roughness'].default_value=rough
    p.inputs['Metallic'].default_value=metal
    m.diffuse_color=(*rgb(color),1)
    if TEXTURE_DIR is not None:
        path=TEXTURE_DIR/('T_'+name+'.png')
        if path.exists():
            tex=m.node_tree.nodes.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(path),check_existing=True)
            m.node_tree.links.new(tex.outputs['Color'],p.inputs['Base Color'])
    if name=='Paper':
        p.inputs['Emission Color'].default_value=(*rgb(color),1)
        p.inputs['Emission Strength'].default_value=.22
    MATS[name]=m
    return m

def done(o,name,mat,parent=None):
    o.name=name; o.data.materials.append(material(mat))
    if parent:
        o.parent=parent
    PARTS.append(o)
    return o

def box(name,p,s,mat='Oak',bevel=.035,parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1,location=p); o=bpy.context.object
    o.scale=s; bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    if bevel:
        m=o.modifiers.new('Soft carved edges','BEVEL'); m.width=min(bevel,min(s)*.36); m.segments=2
        bpy.ops.object.modifier_apply(modifier=m.name)
        m=o.modifiers.new('Weighted normals','WEIGHTED_NORMAL'); m.keep_sharp=True
        bpy.ops.object.modifier_apply(modifier=m.name)
    return done(o,name,mat,parent)

def ellipsoid(name,p,s,mat='Cream',parent=None,segments=24,rings=12):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segments,ring_count=rings,radius=1,location=p)
    o=bpy.context.object; o.scale=s
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    for f in o.data.polygons: f.use_smooth=True
    return done(o,name,mat,parent)

def lathe(name,profile,mat='Oak',p=(0,0,0),n=32,parent=None):
    v=[]; faces=[]
    for r,z in profile:
        for i in range(n):
            a=2*math.pi*i/n; v.append((r*math.cos(a),r*math.sin(a),z))
    for k in range(len(profile)-1):
        for i in range(n): faces.append((k*n+i,k*n+(i+1)%n,(k+1)*n+(i+1)%n,(k+1)*n+i))
    faces += [tuple(range(n-1,-1,-1)),tuple((len(profile)-1)*n+i for i in range(n))]
    mesh=bpy.data.meshes.new(name); mesh.from_pydata(v,[],faces); mesh.update()
    o=bpy.data.objects.new(name,mesh); bpy.context.collection.objects.link(o); o.location=p
    for f in mesh.polygons: f.use_smooth=len(f.vertices)==4
    # Cylindrical UVs are stable across all pieces and export with the mesh.
    uv=mesh.uv_layers.new(name='UVMap')
    z0=profile[0][1]; span=max(.01,profile[-1][1]-z0)
    for face in mesh.polygons:
        for li in face.loop_indices:
            vi=mesh.loops[li].vertex_index; k,i=divmod(vi,n)
            uv.data[li].uv=(i/n,(profile[k][1]-z0)/span)
    return done(o,name,mat,parent)

def tube(name,points,r,mat='Brass',parent=None):
    curve=bpy.data.curves.new(name,'CURVE'); curve.dimensions='3D'; curve.resolution_u=1
    curve.bevel_depth=r; curve.bevel_resolution=1; curve.resolution_u=8
    spline=curve.splines.new('POLY'); spline.points.add(len(points)-1)
    for pt,co in zip(spline.points,points): pt.co=(*co,1)
    o=bpy.data.objects.new(name,curve); bpy.context.collection.objects.link(o)
    bpy.context.view_layer.objects.active=o; o.select_set(True)
    bpy.ops.object.convert(target='MESH'); o=bpy.context.object; o.select_set(False)
    for f in o.data.polygons:f.use_smooth=True
    return done(o,name,mat,parent)

def ring(name,center,r,wire=.025,mat='Brass',plane='xy',parent=None):
    pts=[]
    for i in range(33):
        a=i*math.tau/32; x,y=r*math.cos(a),r*math.sin(a)
        d=(x,y,0) if plane=='xy' else (x,0,y) if plane=='xz' else (0,x,y)
        pts.append(tuple(center[k]+d[k] for k in range(3)))
    return tube(name,pts,wire,mat,parent)

def moon(name,p,r=.15,mat='Brass'):
    d=.42*r; ri=.82*r; x=(r*r-ri*ri+d*d)/(2*d); y=math.sqrt(r*r-x*x)
    a=math.atan2(y,x); b=math.atan2(y,x-d)
    outline=[(r*math.cos(a+(math.tau-2*a)*i/20),r*math.sin(a+(math.tau-2*a)*i/20)) for i in range(21)]
    outline += [(d+ri*math.cos(-b-(math.tau-2*b)*i/20),ri*math.sin(-b-(math.tau-2*b)*i/20)) for i in range(1,20)]
    v=[(p[0]+x,p[1]+dy,p[2]+z) for dy in (-.018,.018) for x,z in outline]; n=len(outline)
    f=[tuple(range(n-1,-1,-1)),tuple(range(n,2*n))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
    me=bpy.data.meshes.new(name);me.from_pydata(v,[],f);me.update();o=bpy.data.objects.new(name,me);bpy.context.collection.objects.link(o)
    return done(o,name,mat)

def tassel(p,length=.2,mat='Coral'):
    ellipsoid('Knot',p,(.04,.04,.045),mat)
    for i in range(5):
        a=i*math.tau/5
        tube('Tassel',[(p[0],p[1],p[2]),(p[0]+math.cos(a)*.035,p[1]+math.sin(a)*.035,p[2]-length)],.014,mat)

def lantern(kind):
    royal=kind in ('royal','vault'); cursed=kind=='cursed'; bell=kind=='bell'
    w=.3 if not royal else .36; h=.64 if not royal else .8
    z=.31; sides=8 if cursed else 12
    profile=[(.11,z),(.23,z+.06),(w,z+.18),(w*1.05,z+h*.52),(w*.9,z+h*.82),(.17,z+h)]
    if cursed: profile=[(.12,z),(.27,z+.05),(.33,z+.3),(.23,z+.62),(.14,z+.7)]
    lathe('Light',profile,'Paper',n=40 if not cursed else 8)
    for i in range(sides):
        a=i*math.tau/sides
        tube('Bamboo rib',[(r*math.cos(a),r*math.sin(a),zz) for r,zz in profile],.011,'Brass' if royal else 'OakLight')
    for zz,rr in ((z,.19),(z+h,.19)):
        lathe('Lantern cap',[(rr,zz-.03),(rr+.025,zz),(rr+.025,zz+.035),(rr,zz+.05)],'Jade' if royal else 'OakDark')
        ring('Cap inlay',(0,0,zz+.028),rr+.026,.009)
    ring('Carry handle',(0,0,z+h+.12),.12,.017,'Brass','xz')
    tassel((0,0,z-.03),.19,'Indigo' if cursed else 'Coral')
    if bell:
        lathe('Bell',[(.045,.12),(.065,.16),(.05,.24),(.02,.27)],'Brass')
        ellipsoid('Bell clapper',(0,0,.105),(.025,.025,.025),'Ink')
    if royal:
        for i in range(6):
            a=i*math.tau/6
            ellipsoid('Crown pearl',(.17*math.cos(a),.17*math.sin(a),z+h+.08),(.045,.045,.07),'Brass')
        moon('Moon seal',(0,w*1.03,z+h*.55),.13)
    if cursed:
        for x in (-.095,.095):
            eye=box('Seal eye',(x,.288,.7),(.04,.025,.09),'Indigo',.014);eye.rotation_euler[1]=x*3
    if kind=='vault':
        for a in range(0,360,90):
            rad=math.radians(a)
            ring('Treasure charm',(.24*math.cos(rad),.24*math.sin(rad),.55),.055,.012,'Jade','xz')

def coffer():
    box('Coffer body',(0,0,.38),(1.22,.76,.58),'Oak',.09)
    for x in (-.52,.52):
        box('Jade corner',(x,0,.38),(.15,.79,.62),'Jade',.05)
        ring('Side grip',(x*1.54,0,.48),.15,.036,'Brass','yz')
        box('Grip mount',(x*1.19,0,.48),(.1,.24,.22),'Brass')
    profile=[(-.42,.68)]+[(.42*math.cos(i*math.pi/16),.68+.32*math.sin(i*math.pi/16)) for i in range(16)]
    n=len(profile);vertices=[(x,y,z) for x in (-.625,.625) for y,z in profile]
    faces=[tuple(range(n-1,-1,-1)),tuple(range(n,2*n))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
    me=bpy.data.meshes.new('Arched lid');me.from_pydata(vertices,[],faces);me.update();o=bpy.data.objects.new('Arched lid',me);bpy.context.collection.objects.link(o);done(o,'Arched lid','OakLight')
    for i in range(1,7):
        a=i*math.pi/7;tube('Lid plank seam',[(-.62,.425*math.cos(a),.68+.325*math.sin(a)),(.62,.425*math.cos(a),.68+.325*math.sin(a))],.006,'OakDark')
    for x in (-.49,.49):
        tube('Arched brass band',[(x,.438*math.cos(i*math.pi/24),.68+.338*math.sin(i*math.pi/24)) for i in range(25)],.035,'Brass')
        for y in (-.4,.4):box('Body band',(x,y,.36),(.065,.065,.57),'Brass')
    lathe('Moon pedestal',[(.1,1),(.12,1.04),(.08,1.08)],'Jade')
    moon('Crest moon',(0,0,1.2),.12)
    moon('Crescent lock',(0,.438,.48),.17)
    ellipsoid('Lock gem',(0,.47,.38),(.065,.025,.07),'Jade')
    for x in (-.52,.52):
        for y in (-.32,.32): ellipsoid('Rivet',(x,y,.86),(.025,.025,.018),'Brass')
    tassel((.35,.45,.55),.23)

def pouch():
    lathe('Pouch',[(.1,0),(.2,.06),(.23,.22),(.18,.37),(.1,.43),(.13,.5)],'Coral',n=20)
    for i in range(10):
        a=i*math.tau/10
        tube('Gather',[(.14*math.cos(a),.14*math.sin(a),.42),(.19*math.cos(a),.19*math.sin(a),.3)],.009,'OakLight')
    ring('Cord',(0,0,.42),.12,.022,'Brass')
    moon('Pouch seal',(0,.222,.21),.09)
    tassel((.13,.07,.43),.2,'Indigo')
    for i in range(3): lathe('Coin',[(.07,.48+i*.018),(.07,.495+i*.018)],'Brass',p=(i*.035-.035,0,0),n=16)

def crate():
    for i in range(5):
        x=-.4+i*.2
        for y in (-.41,.41): box('Crate plank',(x,y,.42),(.185,.08,.78),'OakLight')
    for i in range(4):
        y=-.3+i*.2
        for x in (-.46,.46): box('Side plank',(x,y,.42),(.08,.185,.78),'Oak')
    for y in (-.455,.455):
        for z in (.13,.7): box('Crate brace',(0,y,z),(1,.07,.1),'OakDark')
    for i in range(5): box('Lid plank',(-.4+i*.2,0,.84),(.19,.86,.08),'OakLight')
    moon('Crate stamp',(0,.5,.44),.12,'Brass')

def steamer():
    for k in range(3):
        z=.04+k*.16
        lathe('Steamer basket',[(.28,z),(.32,z+.025),(.32,z+.14),(.3,z+.15)],'OakLight')
        for zz in (z+.02,z+.13):ring('Woven rim',(0,0,zz),.325,.014,'OakDark')
        for i in range(16):
            a=i*math.tau/16;tube('Bamboo weave',[(.321*math.cos(a),.321*math.sin(a),z+.03),(.321*math.cos(a+.06),.321*math.sin(a+.06),z+.12)],.006,'Oak')
    for x,y in ((-.13,-.1),(.13,-.1),(0,.13)):
        ellipsoid('Dumpling',(x,y,.52),(.12,.12,.09),'Cream')
        for a in range(6):
            t=a*math.tau/6;tube('Dumpling fold',[(x,y,.61),(x+math.cos(t)*.07,y+math.sin(t)*.07,.56)],.008,'Paper')

def teapot():
    lathe('Tea pot',[(.12,.02),(.23,.08),(.29,.22),(.26,.38),(.16,.44)],'Jade')
    lathe('Lid',[(.17,.44),(.19,.46),(.1,.51),(.02,.52)],'Brass')
    ellipsoid('Lid knob',(0,0,.54),(.045,.045,.045),'Jade')
    tube('Spout',[(.19,0,.22),(.3,0,.24),(.4,0,.36),(.44,0,.42)],.055,'Jade')
    ring('Spout lip',(.44,0,.42),.057,.012,'Brass')
    pts=[(-.2-.17*math.sin(i*math.pi/20),0,.24+.19*math.cos(i*math.pi/20)) for i in range(21)]
    tube('Tea handle',pts,.035,'OakDark')
    moon('Tea moon',(0,.276,.25),.075,'Cream')

def teacup():
    lathe('Cup',[(.075,0),(.1,.025),(.14,.19),(.13,.205),(.11,.18),(.075,.055)],'Jade')
    ring('Cup rim',(0,0,.2),.135,.009,'Brass')
    lathe('Tea',[(.112,.178),(.112,.18)],'OakDark')
    lathe('Saucer',[(.05,0),(.19,.012),(.2,.028),(.12,.035)],'Cream')

def silk():
    o=lathe('Silk roll',[(.13,0),(.17,.02),(.17,.63),(.13,.65)],'Tint');o.rotation_euler[0]=math.pi/2;o.location=(0,.32,.18)
    for y in (-.31,.31):
        ring('Fabric spiral',(0,y,.18),.13,.011,'Cream','xz')
        ring('Fabric spiral',(0,y,.18),.09,.011,'Cream','xz')
        ring('Fabric core',(0,y,.18),.035,.015,'OakDark','xz')
    box('Fabric band',(0,0,.18),(.355,.06,.36),'Brass',.025)

def basket():
    lathe('Basket',[(.21,0),(.32,.09),(.38,.4),(.36,.43),(.32,.39),(.26,.09)],'OakLight')
    for z in (.08,.14,.2,.26,.32,.4): ring('Wicker',(0,0,z),.28+z*.22,.011,'OakDark')
    ring('Basket lip',(0,0,.42),.37,.025,'Oak')
    for i in range(7):
        a=i*2.4;r=.2*math.sqrt(i/7)
        ellipsoid('Fruit',(r*math.cos(a),r*math.sin(a),.44),(.115,.115,.1),'Coral' if i%2 else 'Paper')
        ellipsoid('Leaf',(r*math.cos(a),r*math.sin(a),.54),(.04,.025,.015),'Leaf')

def cart():
    for i in range(6):box('Bed plank',(-.5+i*.2,0,.53),(.185,1.65,.12),'OakLight')
    for x in (-.65,.65):
        for y in (-.56,.56):
            w=lathe('Wheel',[(.26,-.075),(.31,-.055),(.31,.055),(.26,.075)],'OakDark')
            w.rotation_euler[1]=math.pi/2;w.location=(x,y,.31)
            ring('Wheel rim',(x,y,.31),.27,.022,'Brass','yz')
            for a in range(8):
                t=a*math.tau/8;tube('Wheel spoke',[(x,y,.31),(x,y+.25*math.cos(t),.31+.25*math.sin(t))],.022,'OakLight')
            ellipsoid('Wheel hub',(x,y,.31),(.08,.07,.07),'Brass')
    for y in (-.79,.79):
        for k in range(3):box('Tail board',(0,y,.68+k*.18),(1.18,.09,.14),'Oak')
    for x in (-.59,.59):
        for k in range(3):box('Side board',(x,0,.68+k*.18),(.09,1.65,.14),'OakLight')
        tube('Cart handle',[(x,0,.48),(x,1.62,.57)],.047,'OakDark')
        for y in (-.78,.78):box('Corner post',(x,y,.82),(.1,.1,.7),'OakDark')
    box('Cart Cloth',(0,0,1.13),(1.1,1.5,.1),'Tint',.045)
    moon('Cart moon',(0,-.85,.88),.16)

def stall():
    for x in (-1.72,1.72):
        for y in (-1.6,1.6):
            box('Timber post',(x,y,1.35),(.16,.16,2.7),'OakDark')
            box('Post foot',(x,y,.12),(.25,.25,.22),'Brass')
    box('Counter base',(0,0,.61),(3.8,4.15,1.22),'Oak',.06)
    for i in range(12):
        x=-1.78+i*.324
        box('Counter face plank',(x,-2.1,.68),(.3,.08,1.03),'OakLight' if i%3 else 'Oak')
    box('Counter top',(0,0,1.3),(4.05,4.4,.14),'OakDark')
    box('Color Cloth',(0,0,1.39),(3.96,4.28,.035),'Tint',.01)
    for x in (-1.92,1.92):box('Brass counter edge',(x,-2.18,1.32),(.08,.07,.15),'Brass')
    # Curved awning with alternating broad woven strips, plus scalloped valance.
    for i in range(10):
        x0=-2.3+i*.46;v=[]
        for side in (x0,x0+.458):
            for j in range(13):
                y=-2.25+j*4.9/12;z=2.68+.48*math.sin(j*math.pi/12)
                v.append((side,y,z))
        f=[(j,j+1,j+14,j+13) for j in range(12)]
        me=bpy.data.meshes.new('Canopy');me.from_pydata(v,[],f);me.update()
        o=bpy.data.objects.new('Canopy',me);bpy.context.collection.objects.link(o);done(o,'Canopy','Cream' if i%3==0 else 'Tint')
        sol=o.modifiers.new('Cloth thickness','SOLIDIFY');sol.thickness=.018;bpy.context.view_layer.objects.active=o;bpy.ops.object.modifier_apply(modifier=sol.name)
        box('Valance',(x0+.23,-2.25,2.57),(.455,.05,.2),'Cream' if i%3==0 else 'Tint',.065)
        ellipsoid('Scallop',(x0+.23,-2.25,2.47),(.225,.028,.09),'Cream' if i%3==0 else 'Tint')
    for y in (-1.6,1.6):box('Roof cross beam',(0,y,2.68),(3.8,.16,.15),'OakDark')
    box('Shop Sign Frame',(0,-1.88,3.06),(2.9,.18,.67),'OakLight',.08)
    box('Shop Sign',(0,-1.995,3.06),(2.7,.05,.49),'Indigo',.05)
    for x in (-1.25,1.25):ellipsoid('Sign rivet',(x,-2.03,3.06),(.025,.015,.025),'Brass')

def character(cat=False,merchant=False):
    fur='Cream' if cat or merchant else 'FurTint'
    ellipsoid('Body',(0,0,.72),(.46,.35,.55),fur)
    ellipsoid('Head',(0,.015,1.27),(.43,.36,.36),fur,segments=32,rings=16)
    for side in (-1,1):
        if cat:
            ear=lathe('Pointy Ear',[(.16,0),(.15,.13),(.02,.39)],fur,p=(side*.3,0,1.48),n=3)
            ear.rotation_euler[1]=side*.2
            ellipsoid('Inner ear',(side*.3,.085,1.68),(.075,.025,.13),'Coral')
        else:
            ellipsoid('Ear',(side*.32,0,1.53),(.135,.08,.19),fur)
            ellipsoid('Inner ear',(side*.32,.065,1.54),(.072,.024,.1),'Coral')
        ellipsoid('Cheek',(side*.21,.333,1.19),(.12,.038,.065),'Coral')
        eye=ellipsoid('Eye',(side*.145,.341,1.32),(.06,.034,.083),'Ink')
        glint=ellipsoid('Eye glint',(side*.145-.015,.372,1.347),(.018,.012,.021),'Cream')
        # Keep glints parented to the animated eye without changing their world pose.
        glint.parent=eye;glint.matrix_parent_inverse=eye.matrix_world.inverted()
        ellipsoid('Foot',(side*.225,.075,.145),(.19,.25,.14),'OakDark' if not cat else 'Cream')
        ellipsoid('Delivery Paw' if not cat else 'Paw',(side*.46,.02,.77),(.105,.12,.22),fur)
    ellipsoid('Muzzle',(0,.34,1.2),(.19,.045,.12),'Cream')
    ellipsoid('Nose',(0,.398,1.25),(.043,.026,.032),'Ink')
    tube('Smile',[(-.07,.39,1.17),(0,.408,1.146),(.07,.39,1.17)],.009,'Ink')
    if cat:
        for side in (-1,1):
            for i in (-1,0,1):tube('Whisker',[(side*.2,.35,1.2),(side*.46,.29,1.2+i*.05)],.006,'OakDark')
        ring('Collar',(0,0,1.02),.35,.05,'Coral')
        lathe('Collar bell',[(.055,.92),(.075,.96),(.045,1.04)],'Brass',p=(0,.37,0),n=16)
        tube('Tail',[(0,-.29,.55),(.3,-.48,.65),(.42,-.52,1.04),(.32,-.5,1.22)],.065,fur)
    else:
        box('Scarf',(0,0,1.02),(.59,.6,.11),'Coral',.04)
        flap=box('Scarf tail',(.25,-.3,.85),(.13,.065,.4),'Coral',.04);flap.rotation_euler[1]=-.25
        bag=box('Backpack',(0,-.36,.73),(.51,.23,.56),'Oak',.08)
        box('Bag flap',(0,-.505,.93),(.54,.07,.2),'OakLight',.06)
        box('Bag clasp',(0,-.55,.85),(.065,.03,.12),'Brass',.015)
        for x in (-.2,.2):tube('Bag strap',[(x,-.18,.4),(x,-.49,.7),(x,-.2,1.05)],.025,'OakDark')
        for x in (-.18,.18):
            for z in (.52,.58,.64,.7):box('Bag stitch',(x,-.49,z),(.026,.012,.009),'Cream',0)
        moon('Bag moon',(0,-.5,.65),.1)
    if merchant:
        box('Apron',(0,.31,.65),(.56,.08,.57),'Jade',.07)
        lathe('Merchant hat',[(.13,1.57),(.5,1.6),(.44,1.67),(.24,1.81),(.02,1.85)],'OakLight')

def simple(kind):
    if kind=='moon_hat':
        lathe('Moon hat',[(.06,0),(.5,.02),(.5,.07),(.29,.12),(.25,.3),(.08,.38)],'Indigo')
        ring('Hat band',(0,0,.14),.285,.025,'Brass');moon('Hat moon',(0,.27,.23),.09)
        tassel((.36,0,.08),.18,'Coral')
    elif kind=='petal_cape':
        vertices=[]
        for row in range(7):
            t=row/6
            for col in range(9):
                u=(col-4)/4;vertices.append((u*(.25+t*.18),-.05-t*.13+.035*math.cos(u*math.pi*3),.8*(1-t)+.035*math.cos(u*math.pi*3)))
        faces=[(r*9+c,r*9+c+1,(r+1)*9+c+1,(r+1)*9+c) for r in range(6) for c in range(8)]
        me=bpy.data.meshes.new('Petal cape');me.from_pydata(vertices,[],faces);me.update();o=bpy.data.objects.new('Petal cape',me);bpy.context.collection.objects.link(o);done(o,'Petal cape','Coral')
        solid=o.modifiers.new('Cloth thickness','SOLIDIFY');solid.thickness=.015;bpy.context.view_layer.objects.active=o;bpy.ops.object.modifier_apply(modifier=solid.name)
        tube('Cape hem',[vertices[6*9+c] for c in range(9)],.012,'Brass')
        for side in (-1,1):ellipsoid('Cape clasp',(side*.18,-.03,.77),(.035,.025,.035),'Brass')
    elif kind=='screen':
        box('Screen panel',(0,0,1.1),(3,.24,2.15),'Oak',.05)
        for x in (-1.43,1.43):box('Screen post',(x,0,1.13),(.14,.33,2.25),'OakDark')
        for i in range(9):box('Screen slat',(-1.3+i*.325,-.15,1.1),(.04,.06,1.9),'OakLight',.015)
        box('Screen cloth',(0,-.19,1.75),(2.7,.035,.6),'Tint',.015)
        for x in (-1.3,1.3):ellipsoid('Screen finial',(x,0,2.3),(.06,.06,.08),'Brass')
    elif kind=='facade':
        box('House wall',(0,0,2.6),(3.4,8.5,5.2),'Oak',.04)
        for side in (-1,1):
            for y in (-4,-2,0,2,4):box('Wall framing',(side*1.72,y,2.55),(.12,.15,5.1),'OakDark')
            for z in (.3,2.5,4.7):box('Wall beam',(side*1.73,0,z),(.14,8.5,.14),'OakDark')
            for y in (-2.8,0,2.8):
                box('Window frame',(side*1.77,y,3.5),(.12,1.3,1.4),'OakLight')
                box('Window paper',(side*1.85,y,3.5),(.035,1.15,1.25),'Paper')
                for dy in (-.4,0,.4):box('Window lattice',(side*1.88,y+dy,3.5),(.04,.035,1.27),'OakDark',.008)
                for dz in (-.4,0,.4):box('Window lattice',(side*1.89,y,3.5+dz),(.04,1.17,.035),'OakDark',.008)
        box('Eaves',(0,0,5.24),(4.1,9.05,.22),'Indigo',.07)
        for y in range(13):box('Roof tile seam',(0,-4.2+y*.7,5.38),(4.15,.08,.1),'Jade',.03)
    elif kind=='entry_arch':
        for x in (-6.2,6.2):
            box('Arch post',(x,0,2.25),(.48,.5,4.5),'OakDark',.06)
            box('Arch base',(x,0,.3),(.8,.85,.6),'Jade',.07)
            box('Post collar',(x,0,3.8),(.55,.57,.16),'Brass')
        box('Arch beam',(0,0,4.6),(13.7,.8,.5),'OakLight',.08)
        for side in (-1,1):
            tube('Curved eaves',[(side*i*.7,0,5.1+.2*(i/10)**3) for i in range(11)],.2,'Jade')
        roof=[]
        for y in (-1.05,0,1.05):
            for i in range(21):
                x=-7+i*.7;roof.append((x,y,5.16+.22*(abs(x)/7)**3+(.16 if y==0 else 0)))
        faces=[(row*21+i,row*21+i+1,(row+1)*21+i+1,(row+1)*21+i) for row in range(2) for i in range(20)]
        me=bpy.data.meshes.new('Gate roof');me.from_pydata(roof,[],faces);me.update();o=bpy.data.objects.new('Gate roof',me);bpy.context.collection.objects.link(o);done(o,'Gate roof','Jade')
        mod=o.modifiers.new('Roof thickness','SOLIDIFY');mod.thickness=.12;bpy.context.view_layer.objects.active=o;bpy.ops.object.modifier_apply(modifier=mod.name)
        for i in range(21):
            x=-7+i*.7;z=5.19+.22*(abs(x)/7)**3
            tube('Roof tile rib',[(x,-1.05,z),(x,0,z+.16),(x,1.05,z)],.025,'Indigo')
        box('Welcome sign',(0,-.5,4.6),(5.2,.16,.8),'Indigo',.08)
        for x in (-2.5,2.5):box('Sign border',(x,-.61,4.6),(.05,.04,.7),'Brass')
    elif kind=='warehouse_door':
        for x in (-.85,.85):
            box('Door leaf',(x,0,1.4),(1.64,.26,2.8),'Jade',.06)
            for k in range(5):box('Door plank',(x-.65+k*.32,.15,1.4),(.025,.04,2.65),'OakDark',.005)
            for z in (.3,2.5):box('Door brace',(x,.18,z),(1.63,.1,.1),'Brass')
            ring('Door handle',(x*.2,.24,1.35),.12,.025,'Brass','xz')
        moon('Door seal',(0,.24,1.7),.16)
    elif kind=='wind_chime':
        lathe('Bell',[(.12,.18),(.18,.24),(.15,.4),(.08,.5)],'Brass')
        tube('String',[(0,0,.5),(0,0,.8)],.012,'OakDark')
        box('Paper wish',(0,0,.1),(.12,.02,.3),'Coral');moon('Wish seal',(0,.02,.12),.045)
    elif kind=='key':
        ring('Key bow',(0,0,.39),.12,.038,'Brass','xz');box('Key stem',(0,0,.18),(.055,.055,.34),'Brass')
        for z in (.05,.14):box('Key tooth',(.06,0,z),(.12,.055,.045),'Brass')
    elif kind=='fish':
        ellipsoid('Fish',(0,0,.13),(.28,.105,.13),'Jade')
        tail=lathe('Fish tail',[(.01,0),(.14,.16)],'Coral',p=(-.33,0,.13),n=3);tail.rotation_euler[1]=math.pi/2
        for side in (-1,1):ellipsoid('Fish eye',(.16,side*.09,.16),(.024,.012,.024),'Ink')
    elif kind=='smoke_pot':
        lathe('Smoke pot',[(.1,0),(.2,.06),(.22,.2),(.14,.34),(.12,.39)],'Indigo')
        lathe('Pot lid',[(.12,.39),(.14,.42),(.03,.46)],'Brass')
        ring('Pot band',(0,0,.15),.222,.018,'Coral');moon('Pot moon',(0,.21,.24),.06)
    elif kind=='street_lamp':
        lathe('Lamp base',[(.24,0),(.27,.1),(.14,.2),(.09,.3)],'OakDark')
        lathe('Lamp post',[(.06,.2),(.06,2.45)],'Oak')
        tube('Lamp arm',[(0,0,2.3),(0,.32,2.6),(0,.75,2.65),(0,.88,2.5)],.05,'OakDark')
        start=len(PARTS);lantern('paper')
        for o in PARTS[start:]:o.location+=Vector((0,.85,1.1))
    elif kind=='sign_frame':
        box('Sign frame',(0,0,.38),(1.25,.12,.7),'OakLight',.07)
        box('Sign inset',(0,.08,.38),(1.1,.04,.53),'Indigo',.05)
        for x in (-.52,.52):ring('Sign hook',(x,0,.78),.06,.012,'Brass','xz')
    elif kind=='stone_tile':
        for x in range(3):
            for y in range(3):
                z=.012*math.sin(x*3+y)
                o=box('Paving stone',(-.66+x*.66,-.66+y*.66,z),(.635,.635,.055),'Stone',.035)
                o.rotation_euler[2]=.008*math.sin(x+y*2)
    elif kind=='planter':
        lathe('Plant pot',[(.2,0),(.27,.08),(.32,.48),(.34,.51),(.28,.53),(.24,.12)],'Jade')
        lathe('Soil',[(.27,.47),(.27,.48)],'OakDark')
        for i in range(5):
            a=i*2.4; p=(.08*math.cos(a),.08*math.sin(a),1.05+i*.06)
            tube('Bamboo stem',[(0,0,.45),p],.018,'OakLight')
            for j in (-1,1):
                leaf=ellipsoid('Bamboo leaf',(p[0]+j*.13,p[1],p[2]-.12),(.22,.035,.075),'Leaf',segments=12,rings=6);leaf.rotation_euler[1]=j*.55

def make(name):
    if name.startswith('lantern_'):lantern(name.split('_')[1])
    elif name=='moon_coffer':coffer()
    elif name=='coin_pouch':pouch()
    elif name=='delivery_cart':cart()
    elif name=='stall':stall()
    elif name=='steamer':steamer()
    elif name=='teapot':teapot()
    elif name=='teacup':teacup()
    elif name=='silk_roll':silk()
    elif name=='basket':basket()
    elif name=='crate':crate()
    elif name in ('player','cat','merchant'):character(name=='cat',name=='merchant')
    else:simple(name)

def select(objects):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objects:o.select_set(True)
    bpy.context.view_layer.objects.active=objects[0]

def bounds(objects):
    pts=[o.matrix_world@Vector(c) for o in objects for c in o.bound_box]
    mn=[min(p[k] for p in pts) for k in range(3)];mx=[max(p[k] for p in pts) for k in range(3)]
    return mn,mx

def export(objects,folder,name):
    select(objects);stem='SM_'+name
    before=bounds(objects)
    # Unity's FBX import basis includes a half turn compared with glTF. Bake that
    # compensation into the exported nodes; the runtime prefab can then stay at identity.
    roots=[o for o in objects if o.parent not in objects]
    rest={o:o.matrix_world.copy() for o in roots}
    turn=Matrix.Rotation(math.pi,4,'Z')
    try:
        for o,matrix in rest.items():o.matrix_world=turn@matrix
        bpy.context.view_layer.update();fbx_bounds=bounds(objects)
        bpy.ops.export_scene.fbx(filepath=str(folder/(stem+'.fbx')),use_selection=True,object_types={'MESH'},
            add_leaf_bones=False,axis_forward='-Z',axis_up='Y',apply_unit_scale=True,bake_anim=False,
            apply_scale_options='FBX_SCALE_UNITS',bake_space_transform=True,mesh_smooth_type='FACE',use_tspace=True,
            use_mesh_modifiers=True,path_mode='RELATIVE')
    finally:
        for o,matrix in rest.items():o.matrix_world=matrix
        bpy.context.view_layer.update()
    bpy.ops.export_scene.gltf(filepath=str(folder/(stem+'.glb')),export_format='GLB',use_selection=True,export_yup=True)
    triangles=sum(sum(len(p.vertices)-2 for p in o.data.polygons) for o in objects)
    # Re-import the actual FBX in a separate collection and compare geometry/count.
    known=set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=str(folder/(stem+'.fbx')),use_anim=False)
    imported=[o for o in bpy.data.objects if o not in known]
    meshes=[o for o in imported if o.type=='MESH'];actual=sum(sum(len(p.vertices)-2 for p in o.data.polygons) for o in meshes)
    problems=[]
    if actual!=triangles:problems.append(f'triangles {triangles} != {actual}')
    after=bounds(meshes)
    if any(abs(fbx_bounds[k][i]-after[k][i])>.002 for k in (0,1) for i in range(3)):
        problems.append('FBX bounds changed')
    for o in imported:bpy.data.objects.remove(o,do_unlink=True)
    return {'fbx':stem+'.fbx','glb':stem+'.glb','triangles':triangles,
            'boundsUnity':{'min':[before[0][0],before[0][2],before[0][1]],
                           'max':[before[1][0],before[1][2],before[1][1]]},'exportProblems':problems}

def render(objects,path,size=384,transparent=False):
    scene=bpy.context.scene
    mn,mx=bounds(objects);center=Vector([(a+b)/2 for a,b in zip(mn,mx)]);span=max(b-a for a,b in zip(mn,mx))
    camera=bpy.data.objects['ArtCamera'];camera.location=center+Vector((span*1.2,span*1.7,span*.95))
    camera.rotation_euler=(center-camera.location).to_track_quat('-Z','Y').to_euler()
    camera.data.type='ORTHO';camera.data.ortho_scale=span*1.42
    for o in bpy.data.objects:
        if o.type=='MESH':o.hide_render=o not in objects
    scene.render.resolution_x=size;scene.render.resolution_y=size;scene.render.resolution_percentage=100
    scene.render.film_transparent=transparent;scene.render.filepath=str(path)
    bpy.ops.render.render(write_still=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--pieces',required=True);parser.add_argument('--seed',type=int,default=221022);args=parser.parse_args()
    random.seed(args.seed);out=args.output;out.mkdir(parents=True,exist_ok=True);(out/'icons').mkdir(exist_ok=True)
    global TEXTURE_DIR
    TEXTURE_DIR=out/'textures';TEXTURE_DIR.mkdir(exist_ok=True)
    # These are authored seamless material fields, not diffusion images or a substitute for concept generation.
    import numpy as np
    from PIL import Image
    yy,xx=np.mgrid[0:512,0:512]/512
    for name,(color,_,_) in PALETTE.items():
        field=np.ones_like(xx)
        if name.startswith('Oak'):
            warp=xx+.02*np.sin(yy*math.tau*2)+.008*np.sin(yy*math.tau*7)
            field=.94+.035*np.sin(warp*math.tau*19)+.025*np.sin(warp*math.tau*43)+.02*np.cos(yy*math.tau*2)
        elif name in ('Cream','Paper','Tint','FurTint'):
            field=.98+.008*np.sin(xx*math.tau*64)*np.sin(yy*math.tau*64)+.01*np.sin(xx*math.tau*3)
        elif name=='Stone':field=.94+.025*np.sin(xx*math.tau*3+np.cos(yy*math.tau*2))+.02*np.cos(yy*math.tau*5)
        else:field=.98+.015*np.sin(xx*math.tau*2)*np.cos(yy*math.tau*3)
        data=np.clip(field[:,:,None]*np.array(rgb(color))[None,None,:]*255,0,255).astype('uint8')
        Image.fromarray(data).save(TEXTURE_DIR/('T_'+name+'.png'))
    bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
    scene=bpy.context.scene;scene.unit_settings.system='METRIC';scene.unit_settings.scale_length=1
    scene.render.engine='CYCLES';scene.cycles.samples=24;scene.cycles.use_denoising=True
    scene.world.color=(.32,.36,.45);scene.view_settings.view_transform='AgX'
    for name,pos,power,size in [('Key',(4,3,7),1000,5),('Fill',(-4,1,4),700,4),('Rim',(0,-4,6),1100,3)]:
        data=bpy.data.lights.new(name,'AREA');data.energy=power;data.shape='DISK';data.size=size
        o=bpy.data.objects.new(name,data);scene.collection.objects.link(o);o.location=pos;o.rotation_euler=(Vector((0,0,.8))-o.location).to_track_quat('-Z','Y').to_euler()
    data=bpy.data.cameras.new('ArtCamera');camera=bpy.data.objects.new('ArtCamera',data);scene.collection.objects.link(camera);scene.camera=camera
    report={'version':1,'seed':args.seed,'style':'Moonlight / carved oak, satin brass, jade, coral and ivory',
            'axes':'Unity (x,y,z) = Blender (X,Z,Y); +Z front',
            'materials':{name:{'color':'#'+v[0],'roughness':v[1],'metallic':v[2]} for name,v in PALETTE.items()},'pieces':{}}
    names=args.pieces.split(',')
    for i,name in enumerate(names):
        PARTS.clear();make(name);objects=PARTS.copy();bpy.context.view_layer.update()
        roles={o.name:o.data.materials[0].name.removeprefix('M_') for o in objects}
        stats=export(objects,out,name);stats.update(preview='preview_'+name+'.png',icon='icons/'+name+'.png',roles=roles)
        render(objects,out/stats['preview'])
        render(objects,out/stats['icon'],256,True)
        report['pieces'][name]=stats
        for o in objects:o.hide_render=True;o.hide_set(True)
        print(progress_line(i+1,len(names),f'{name}: {stats["triangles"]} triangles'),flush=True)
    (out/'market.json').write_text(json.dumps(report,indent=2))
    from PIL import Image, ImageDraw, ImageFont
    columns=5;tile=256;rows=math.ceil(len(names)/columns)
    board=Image.new('RGB',(columns*tile,rows*(tile+32)),(31,39,48));draw=ImageDraw.Draw(board)
    for i,name in enumerate(names):
        img=Image.open(out/report['pieces'][name]['preview']).convert('RGB').resize((tile,tile))
        x=i%columns*tile;y=i//columns*(tile+32);board.paste(img,(x,y));draw.text((x+10,y+tile+8),name,fill=(239,219,180))
    board.save(out/'review.png')
    return 0

if __name__=='__main__':raise SystemExit(main())
