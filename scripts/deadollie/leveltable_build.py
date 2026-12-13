#!/usr/bin/env python3
"""The two mod tables of the Dead Ollie map, written new (unversioned, like the game's tables): Mod_LevelTable with the row for the map (row name = map
name) and its own caption picture, and TKA_Mod_Table (how the game lists the mod). The editor cannot add the row (fill_data_table_from_json_string leaves
the table empty), and the cooked table is versioned, which uasset_pkg does not read. Field types: the game's LevelTable (0.6.x).

The game's loader looks for /Game/Mod/<pak file name>/TKA_Mod_Table and the tables it lists in that folder, so both tables go to /Game/Mod/<PAK>/; the
level row's Path names the content folder (the game opens /Game/Mod/<Path>/<row name>).

  leveltable_build.py <cooked Content dir> [pak name]   -> <Content>/Mod/<pak name>/Mod_LevelTable and TKA_Mod_Table"""
import os, sys, struct
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.environ.get("ALTUI_DEV") or os.path.join(H, "..", "..", "..", "..", "AltUI", "dev"), "scripts"))   # uasset_*
from uasset_pkg import Package, write_fstr
from uasset_rows import read_table
from uasset_datatable import make_mod_table, new_datatable, finish_table, text_prop, object_prop, texture_import, name_prop, bool_prop, \
    name_array_prop, end_props, _tag

F = {"Caption": "Caption_2_5EB8C1B64099BDFA135D399CE2D14A7E", "Content": "Content_4_1CC2865848F1CA671096DB9EB46B44A1",
     "CaptionImage": "CaptionImage_14_CF802B2A4416CA0B5432F2B839D3F861", "DifficultyMode": "DifficultyMode_15_D6DD39424DA5FAA5BDA735A01F2EA0E4",
     "Type": "Type_18_93D7D1734E4CD8D322F615881E5A2587", "State": "State_35_81A665AE4400DE6B7486A8B8946A005F",
     "PrevLevel": "PrevLevel_48_7E7BAF2644BDB60484D4ACAABF60E0E6", "Rewards": "Rewards_24_1B413D454E36EFE2FEAA488947954D7F",
     "leaderboardname": "leaderboardname_29_FF00E22A4CDC016EADFC66BAD54575E8", "resultistime": "resultistime_26_CCC82AA64C3A23DDA8CE97AD83EC8CF7",
     "Minutes": "Minutes_33_2C3619234AE2CCA3203199B9B7A77CF0", "Path": "Path_38_29D031864C1AAEC692095A930E8FBE41",
     "Decor": "Decor_41_0F818FC442A4D5C0D4E238AD3553C0EE", "MaxPlayers": "MaxPlayers_45_5E00B78E401A679C823F35AB113B9890"}
FOLDER = "DeadOllie"       # the content folder (map, assets)
PAK = "DeadOllie"          # the pak's file name and the folder of its two tables
TITLE = "Dead Ollie"       # shown in the game: map selection and the mod list
MOD_TEXT = ("Dead Ollie: a decayed skatepark with parking lot, street and snack bar, built for the scooter. "
            "Day-night with floodlights.")   # TKA_Mod_Table: the mod list's text
VERSION = 0.1              # TKA_Mod_Table version (no other version source in the repo)
ROWS = [  # (row = map name, caption, description, picture package)
    (FOLDER, TITLE, "A decayed skatepark, built for the scooter.", "/Game/Mod/DeadOllie/Textures/T_DO_Caption")]


def int_prop(pkg, tag, v):
    return _tag(pkg, tag, "IntProperty", 4) + struct.pack("<i", v)


def str_prop(pkg, tag, s):
    v = write_fstr(s)
    return _tag(pkg, tag, "StrProperty", len(v)) + v


def row(pkg, caption, desc, picture):
    return text_prop(pkg, F["Caption"], caption) + text_prop(pkg, F["Content"], desc) \
        + object_prop(pkg, F["CaptionImage"], texture_import(pkg, picture)) \
        + int_prop(pkg, F["DifficultyMode"], -1) + int_prop(pkg, F["Type"], 2) + int_prop(pkg, F["State"], 1) \
        + name_prop(pkg, F["PrevLevel"], "None") + name_array_prop(pkg, F["Rewards"], []) \
        + name_prop(pkg, F["leaderboardname"], "None") + bool_prop(pkg, F["resultistime"], False) \
        + int_prop(pkg, F["Minutes"], 0) + str_prop(pkg, F["Path"], FOLDER) \
        + name_prop(pkg, F["Decor"], "None") + int_prop(pkg, F["MaxPlayers"], 1) + end_props(pkg)


def main(content, pak=PAK):
    d = os.path.join(content, "Mod", pak); os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "Mod_LevelTable.uasset")
    pkg, s = new_datatable("/Game/Mod/%s/Mod_LevelTable" % pak, "Mod_LevelTable", "/Game/Project/Tables/LevelStruct", "LevelStruct")
    finish_table(pkg, s, [(n, row(pkg, c, d_, p)) for n, c, d_, p in ROWS])
    for ext in (".uasset", ".uexp"):
        if os.path.exists(path[:-7] + ext): os.remove(path[:-7] + ext)
    pkg.save(path)
    t = read_table(Package.load(path))
    print("Mod_LevelTable rows", [r.name for r in t.rows])
    # TKA_Mod_Table: how the game lists the mod; its row is named after the folder (= pak)
    mt = os.path.join(d, "TKA_Mod_Table.uasset")
    for ext in (".uasset", ".uexp"):
        if os.path.exists(mt[:-7] + ext): os.remove(mt[:-7] + ext)
    make_mod_table("/Game/Mod/" + pak, TITLE, MOD_TEXT, ["Levels"], VERSION).save(mt)
    print("TKA_Mod_Table", [r.name for r in read_table(Package.load(mt)).rows])


if __name__ == "__main__":
    main(sys.argv[1], *sys.argv[2:3])
