#!/usr/bin/env python3
"""Cooked files the map needs: the map, the two mod tables, AltMapsUI_Options (the start option, amu_options_bp.py) and everything under /Game/Mod/DeadOllie they import, transitively. Unused leftovers (some import workshop mods or
StarterContent that the game lacks) stay out of the pak. The tables come from /Game/Mod/<pak name> (leveltable_build.py writes them over the cooked
copies of the kit's own ones).
  closure.py <cooked Content dir> [pak name]  -> paths relative to Content (Mod/<folder>/...) on stdout"""
import os, sys
TKA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")   # TKA/
sys.path.insert(0, os.path.join(os.environ.get("TKAINFO_DEV") or os.path.join(TKA_ROOT, "TKAInfo", "dev"), "scripts"))   # verify_modpak
sys.path.append(os.path.join(os.environ.get("ALTUI_DEV") or os.path.join(TKA_ROOT, "AltUI", "dev"), "scripts"))        # its pak library
from verify_modpak import imported_packages
D = sys.argv[1]; PAK = sys.argv[2] if len(sys.argv) > 2 else "DeadOllie"; FOLDERS = ("/Game/Mod/DeadOllie/",)
todo = ["Mod/DeadOllie/DeadOllie", "Mod/%s/TKA_Mod_Table" % PAK, "Mod/%s/Mod_LevelTable" % PAK,
        "Mod/%s/AltMapsUI_Options" % PAK]; seen = set()   # AltMapsUI loads it by path (nothing imports it); its struct stays out (AltMapsUI.pak)
while todo:
    rel = todo.pop()
    if rel in seen: continue
    seen.add(rel)
    ua = next((os.path.join(D, rel + e) for e in (".umap", ".uasset") if os.path.exists(os.path.join(D, rel + e))), None)
    if not ua: sys.exit("closure: %s not cooked" % rel)
    ue = ua.rsplit(".", 1)[0] + ".uexp"
    for p in imported_packages(open(ua, "rb").read(), open(ue, "rb").read() if os.path.exists(ue) else b""):
        if p.startswith(FOLDERS): todo.append(p[len("/Game/"):])
for rel in sorted(seen):
    for e in (".umap", ".uasset", ".uexp", ".ubulk"):
        if os.path.exists(os.path.join(D, rel + e)): print(rel + e)
