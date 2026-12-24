"""Deterministic authored meshes. Blender +Z up/+Y front; Unity +Y up/+Z front.

Each moving part keeps its own origin, all assets share named material roles, and
all measurements belong to the engine stage that invokes this module.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path

import bpy
from mathutils import Matrix, Vector
from . import craft_maps, craft_shapes, market_craft, progress_line

MATS = {}
PARTS = []
TEXTURE_DIR = None

def rgb(h):
    return tuple(int(h[i:i+2],16)/255 for i in (0,2,4))

def material(name):
    if name in MATS: return MATS[name]
    color,rough,metal=craft_maps.ROLES[name]
    m=bpy.data.materials.new('M_'+name); m.use_nodes=True
    p=m.node_tree.nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value=(*rgb(color),1)
    p.inputs['Roughness'].default_value=rough
    p.inputs['Metallic'].default_value=metal
    m.diffuse_color=(*rgb(color),1)
    if TEXTURE_DIR is not None:
        tex=m.node_tree.nodes.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(TEXTURE_DIR/('T_'+name+'.png')),check_existing=True)
        m.node_tree.links.new(tex.outputs['Color'],p.inputs['Base Color'])
        if name=='Paper':m.node_tree.links.new(tex.outputs['Color'],p.inputs['Emission Color'])
        surface_maps(m,p,name)
    if name=='Paper':
        p.inputs['Emission Color'].default_value=(*rgb(color),1)
        p.inputs['Emission Strength'].default_value=.22
    MATS[name]=m
    return m

def surface_maps(m,p,name):
    """Normal and Unity mask (R metallic, A smoothness) of a role."""
    normal,mask=(TEXTURE_DIR/f'T_{name}_{kind}.png' for kind in ('normal','metallicsmoothness'))
    nodes,links=m.node_tree.nodes,m.node_tree.links
    def image(path):
        tex=nodes.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(path),check_existing=True)
        tex.image.colorspace_settings.name='Non-Color';tex.image.alpha_mode='CHANNEL_PACKED'
        return tex
    bump=nodes.new('ShaderNodeNormalMap');links.new(image(normal).outputs['Color'],bump.inputs['Color'])
    links.new(bump.outputs['Normal'],p.inputs['Normal'])
    tex=image(mask);split=nodes.new('ShaderNodeSeparateColor');links.new(tex.outputs['Color'],split.inputs['Color'])
    links.new(split.outputs['Red'],p.inputs['Metallic'])
    rough=nodes.new('ShaderNodeMath');rough.operation='SUBTRACT';rough.inputs[0].default_value=1
    links.new(tex.outputs['Alpha'],rough.inputs[1]);links.new(rough.outputs[0],p.inputs['Roughness'])

def crafted(name,seed):
    """Objects of one piece: one mesh per part name, material role and joint; joints keep their pivot and parent."""
    groups,nodes={},{}
    for part in market_craft.build(name,seed):groups.setdefault((part.name,part.role,part.pivot,part.parent),[]).append(part)
    for (label,role,pivot,_),parts in groups.items():
        part=craft_shapes.merge(label,parts);center=pivot or (0,0,0)
        me=bpy.data.meshes.new(label);me.from_pydata((part.verts-center).tolist(),[],part.faces.tolist())
        layer=me.uv_layers.new(name='UVMap');layer.data.foreach_set('uv',part.uv[part.faces.reshape(-1)].astype('f4').ravel())
        me.polygons.foreach_set('use_smooth',[True]*len(me.polygons))
        me.normals_split_custom_set_from_vertices(part.normals.tolist());me.update()
        o=bpy.data.objects.new(label,me);bpy.context.scene.collection.objects.link(o);o.location=center;done(o,label,role)
        nodes[label,pivot]=o
    for (label,_,pivot,parent),o in zip(groups,list(PARTS)[-len(groups):]):
        if parent:o.parent=nodes[parent];o.location=Vector(pivot)-Vector(parent[1])

def write_role_maps():
    """Colour, normal and mask maps of every role."""
    import numpy as np
    from PIL import Image
    for role,(color,rough,metal) in craft_maps.ROLES.items():
        for kind,data in craft_maps.role_maps(role,rgb(color),rough,metal).items():
            suffix='' if kind=='basecolor' else '_'+kind
            Image.fromarray((data*255+.5).astype(np.uint8)).save(TEXTURE_DIR/f'T_{role}{suffix}.png')

def done(o,name,mat):
    o.name=name; o.data.materials.append(material(mat)); PARTS.append(o)

def select(objects):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objects:o.select_set(True)
    bpy.context.view_layer.objects.active=objects[0]

def bounds(objects):
    pts=[o.matrix_world@Vector(c) for o in objects for c in o.bound_box]
    mn=[min(p[k] for p in pts) for k in range(3)];mx=[max(p[k] for p in pts) for k in range(3)]
    return mn,mx

def half_turned(roots,still):
    """Turn a piece half a turn for Unity's FBX import: ``still`` nodes keep no rotation, the mesh turns instead."""
    turn=Matrix.Diagonal((-1,-1,1,1))
    for o in roots:
        if o not in still:o.matrix_world=Matrix.Rotation(math.pi,4,'Z')@o.matrix_world;continue
        for node in (o,*o.children_recursive):node.data.transform(turn);node.location=turn@node.location

def export(objects,folder,name,still=()):
    select(objects);stem='SM_'+name
    before=bounds(objects)
    # Unity's FBX import basis includes a half turn compared with glTF. Bake that
    # compensation into the exported nodes; the runtime prefab can then stay at identity.
    roots=[o for o in objects if o.parent not in objects]
    rest={o:o.matrix_world.copy() for o in roots if o not in still}
    try:
        half_turned(roots,still)
        bpy.context.view_layer.update();fbx_bounds=bounds(objects)
        bpy.ops.export_scene.fbx(filepath=str(folder/(stem+'.fbx')),use_selection=True,object_types={'MESH'},
            add_leaf_bones=False,axis_forward='-Z',axis_up='Y',apply_unit_scale=True,bake_anim=False,
            apply_scale_options='FBX_SCALE_UNITS',bake_space_transform=True,mesh_smooth_type='FACE',use_tspace=True,
            use_mesh_modifiers=True,path_mode='RELATIVE')
    finally:
        for o,matrix in rest.items():o.matrix_world=matrix
        half_turned([o for o in roots if o in still],still)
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
    out=args.output;out.mkdir(parents=True,exist_ok=True);(out/'icons').mkdir(exist_ok=True)
    global TEXTURE_DIR
    TEXTURE_DIR=out/'textures';TEXTURE_DIR.mkdir(exist_ok=True)
    write_role_maps()
    bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
    scene=bpy.context.scene;scene.unit_settings.system='METRIC';scene.unit_settings.scale_length=1
    scene.render.engine='CYCLES';scene.cycles.samples=24;scene.cycles.use_denoising=True
    scene.world.color=(.32,.36,.45);scene.view_settings.view_transform='AgX'
    for name,pos,power,size in [('Key',(4,3,7),1000,5),('Fill',(-4,1,4),700,4),('Rim',(0,-4,6),1100,3)]:
        data=bpy.data.lights.new(name,'AREA');data.energy=power;data.shape='DISK';data.size=size
        o=bpy.data.objects.new(name,data);scene.collection.objects.link(o);o.location=pos;o.rotation_euler=(Vector((0,0,.8))-o.location).to_track_quat('-Z','Y').to_euler()
    data=bpy.data.cameras.new('ArtCamera');camera=bpy.data.objects.new('ArtCamera',data);scene.collection.objects.link(camera);scene.camera=camera
    report={'version':2,'seed':args.seed,'style':'Moonlight / carved oak, satin brass, jade, coral and ivory',
            'axes':'Unity (x,y,z) = Blender (X,Z,Y); +Z front',
            'materials':{name:{'color':'#'+v[0],'roughness':v[1],'metallic':v[2]} for name,v in craft_maps.ROLES.items()},'pieces':{}}
    names=args.pieces.split(',')
    for i,name in enumerate(names):
        PARTS.clear();crafted(name,args.seed);objects=PARTS.copy();bpy.context.view_layer.update()
        roles={o.name:o.data.materials[0].name.removeprefix('M_') for o in objects}
        # The game sets the rotation of a figure's parts from zero, so their nodes must rest at zero; the cat's ears
        # it turns from their rest pose, which it expects half turned.
        still=[o for o in objects if not o.name.startswith('Pointy Ear')]
        stats=export(objects,out,name,still);stats.update(preview='preview_'+name+'.png',icon='icons/'+name+'.png',roles=roles)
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
