import os
import sys
import time
import multiprocessing
import subprocess
import argparse

parser = argparse.ArgumentParser(
    prog='decimateSequence.py',
    description='A simple script to decimate one or several meshes using blender (a recent version, tested with 4.1).',
    epilog='')

parser.add_argument('blenderPath', type=str, help='Path to the blender executable.')
parser.add_argument('decimateRatio', type=float, help='Ratio of faces to keep')
parser.add_argument('srcMesh', type=str, help='Path to the src mesh')
parser.add_argument('dstMesh', type=str, help='Path to the dst mesh')
parser.add_argument('--beginFrame', dest="beginFrame", type=int, help='Index of the first frame. srcMesh and dstMesh will be interpreted as a format string.')
parser.add_argument('--endFrame', dest="endFrame", type=int, help='Index of the last frame. srcMesh and dstMesh will be interpreted as a format string.')
parser.add_argument('--threads', dest="threads", type=int, help='Number of CPU threads to use for a sequence of meshes.')
parser.add_argument('--unwrap', default=False, action='store_true', help='Optionally unwrap the mesh after simplification.')

args = parser.parse_args()

def decimate(input, output):
    return f"""
import os
import bpy
import sys
import time

src = "{input}"
dst = "{output}"

print("Src mesh is:\\n", src)
print("Dst mesh is:\\n", dst)

for obj in bpy.data.objects:
    bpy.data.objects.remove(obj, do_unlink=True)
for mesh in bpy.data.meshes:
    bpy.data.meshes.remove(mesh)

bpy.ops.wm.ply_import(filepath=src)
s1 = time.time()

obj = bpy.data.objects[0]

print("name: {{}}".format(obj.name))
print("{{}} has {{}} verts, {{}} edges, {{}} polys".format(obj.name, len(obj.data.vertices), len(obj.data.edges), len(obj.data.polygons)))

modifierName="DecimateMod"
modifier = obj.modifiers.new(modifierName,"DECIMATE")
modifier.ratio = {args.decimateRatio}
modifier.use_collapse_triangulate = True

bpy.ops.object.modifier_apply(modifier=modifierName, single_user=True)
s2 = time.time()
print("Decimated in", s2-s1, "s")
print("{{}} has {{}} verts, {{}} edges, {{}} polys after decimation".format(obj.name, len(obj.data.vertices), len(obj.data.edges), len(obj.data.polygons)))

if {args.unwrap}:
    bpy.context.view_layer.objects.active = bpy.context.scene.objects[0]
    bpy.ops.object.editmode_toggle()
    bpy.ops.mesh.select_all()
    bpy.ops.uv.smart_project()
    print("Unwrapped mesh!")
    bpy.ops.object.editmode_toggle()

if dst.endswith(".obj"):
    bpy.ops.wm.obj_export(filepath=dst)
elif dst.endswith(".ply"):
    bpy.ops.wm.ply_export(filepath=dst)
else:
    print("Unhandled output mesh format")
    
print("Finished.")
    """

def run_blender_script(code):
    output = subprocess.check_output(f"{args.blenderPath} -b --python-expr '{code}'", shell=True)
    print(output.decode('UTF-8'))

if args.beginFrame:
    pool_args = []
    for frame in range(args.beginFrame, args.endFrame+1):
        srcMesh = args.srcMesh.format(frame)
        dstMesh = args.dstMesh.format(frame)
        script = decimate(srcMesh, dstMesh)
        print(script)
        run_blender_script(script)
        pool_args.append(script)
    if len(pool_args) > 0:
        with multiprocessing.Pool(processes=args.threads) as pool:
            pool.map(run_blender_script, pool_args)
else:
    script = decimate(args.srcMesh, args.dstMesh)
    print(script)
    run_blender_script(script)
