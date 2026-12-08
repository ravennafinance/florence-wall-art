"""Open in Blender (Scripting tab > Open > Run) to stage the test tile for renders.

- Imports out/test_tile/test_tile.glb
- One material per colour role, so you can try accent colours in one place (D4)
- A low sun from the top left (grazing light, like a wall washer) and an orthographic
  top camera, plus a second camera at an angle for the side view of the relief (D5)
"""
import math
from pathlib import Path

import bpy

ROOT = Path(bpy.path.abspath("//")) if bpy.data.filepath else Path.cwd()
GLB = ROOT / "out" / "test_tile" / "test_tile.glb"

COLORS = {  # edit these to try accents
    "buildings": (0.93, 0.91, 0.86),
    "ground": (0.93, 0.91, 0.86),
    "river": (0.72, 0.78, 0.78),
    "green": (0.78, 0.81, 0.72),
    "insert": (0.93, 0.91, 0.86),
}


def material(name, rgb):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1)
    bsdf.inputs["Roughness"].default_value = 0.8  # matte PLA
    return m


bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(GLB))
for ob in bpy.context.scene.objects:
    if ob.type != "MESH":
        continue
    role = "insert" if ob.name.startswith("insert_") else ob.name.split(".")[0]
    ob.data.materials.clear()
    ob.data.materials.append(material(f"pla_{role}", COLORS.get(role, COLORS["buildings"])))

sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
sun.data.energy = 4
sun.rotation_euler = (math.radians(65), 0, math.radians(135))
bpy.context.collection.objects.link(sun)

# glTF is Y-up; Blender's importer converts to Z-up, model units are mm -> scale view
top = bpy.data.objects.new("CamTop", bpy.data.cameras.new("CamTop"))
top.data.type = "ORTHO"
top.data.ortho_scale = 0.27
top.location = (0, 0, 1)
bpy.context.collection.objects.link(top)

side = bpy.data.objects.new("CamAngle", bpy.data.cameras.new("CamAngle"))
side.location = (0.0, -0.35, 0.18)
side.rotation_euler = (math.radians(65), 0, 0)
bpy.context.collection.objects.link(side)

scene = bpy.context.scene
scene.camera = top
scene.render.engine = "CYCLES"
scene.cycles.samples = 64
scene.render.resolution_x = scene.render.resolution_y = 2000
world = bpy.data.worlds.new("World"); scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.3
