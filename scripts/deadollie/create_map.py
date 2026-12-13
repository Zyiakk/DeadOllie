# Editor script (edtest.sh): the map as a copy of the Toxic Velvet map (world settings, game mode), all actors removed; the two mod tables.
import unreal, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from do import MOD, MAP, SRC_MAP
EAL = unreal.EditorAssetLibrary; AT = unreal.AssetToolsHelpers.get_asset_tools(); ELS = unreal.EditorLoadingAndSavingUtils
if not EAL.does_asset_exist(MAP):
    src = ELS.load_map(SRC_MAP)
    new = AT.duplicate_asset("DeadOllie", MOD, src)
    ELS.save_packages([new.get_outer()], False)
world = ELS.load_map(MAP)
n = 0
for a in unreal.EditorLevelLibrary.get_all_level_actors():
    if not isinstance(a, unreal.WorldSettings): unreal.EditorLevelLibrary.destroy_actor(a); n += 1
for t in ("Mod_LevelTable", "TKA_Mod_Table"):
    if not EAL.does_asset_exist(MOD + "/" + t):
        EAL.duplicate_asset("/Game/Mod/ToxicVelvet/" + t, MOD + "/" + t); EAL.save_asset(MOD + "/" + t)   # a duplicate is dirty until saved
ELS.save_packages([world.get_outer()], False)
unreal.log_warning("EDTEST PASS map %s removed=%d" % (MAP, n))
