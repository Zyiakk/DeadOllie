"""Names shared by the Dead Ollie scripts."""
import os
MOD = "/Game/Mod/DeadOllie"
MAP = MOD + "/DeadOllie"
MATS = MOD + "/Materials"
TEX = MOD + "/Textures"
MESH = MOD + "/Meshes"
SRC_MAP = "/Game/Mod/TemplateMap/TemplateMap"   # template: world settings and game mode (as an earlier map)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = os.path.join(REPO, "build", "deadollie")      # build output
ASSETS = os.path.join(REPO, "assets", "deadollie")  # generated textures (gen_textures.py, committed)
PARK = os.path.join(W, "park", "park.json")       # park_layout.py output, read by Blender and the editor scripts
FBX = os.path.join(W, "fbx")
BP = MOD + "/Blueprints"
SKY = MOD + "/Sky"                                # time-of-day curves (sky_data.py, written by sky_assets.py)
