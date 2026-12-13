# Editor script (edtest.sh, after light_material.py and prop_assets.py): stage 5's fittings from build/deadollie/lights
# (tools/blender/deadollie_props.py with kit light_kit) into /Game/Mod/DeadOllie/Meshes/Lights, exactly as the props (prop_assets.run):
# slots onto M_DO_<slot> / MI_DO_<glow slot>, UCX hulls as simple collision, LODs.
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from do import MESH, W
import prop_assets

prop_assets.run(os.path.join(W, "lights"), MESH + "/Lights", "lights")
