"""Build the code-only terrain handoff, including local imports recursively."""

import ast
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent


def package():
    pending = [
        "engine",
        "refine",
        "terrain_demo",
        "player_scene",
        "lod_mesh",
        "test_lod",
        "test_microrelief",
        "test_fractures",
        "test_regolith",
        "test_runoff",
        "test_hydro_levels",
        "test_migration",
        "test_bank_cycle",
        "test_network",
        "sediment_probe",
        "hillslope_compare",
        "test_scarps",
        "test_glacial_relief",
        "test_joints",
        "test_materials",
        "test_strata",
        "test_deposition",
        "test_bed_motion",
        "test_bed_erosion",
        "bed_erosion_probe",
        "long_erosion",
        "test_long_erosion",
        "long_view",
        "active_erosion",
        "test_active_erosion",
        "active_view",
        "iso_probe",
        "iso_view",
        "test_isostasy",
        "test_exchange",
        "world_view",
        "tile_view",
        "biome_view",
        "motion_probe",
        "history_probe",
        "strata_probe",
        "material_probe",
        "joint_probe",
        "joint_map",
        "ice_join_probe",
        "scarp_probe",
        "flood_series",
        "flood_view",
        "hydro_probe",
        "falls",
        "soil_view",
        "terrain",
        "octree",
        "test_terrain",
        "regional_demo",
        "test_refine",
        "compare_folds",
        "test_engine",
        "package_code",
    ]
    files = {
        "sediments.template.html",
        "requirements.txt",
        "player.html",
        "soil.html",
        "migration.html",
    }
    while pending:
        path = ROOT / (pending.pop() + ".py")
        if not path.is_file() or path.name in files:
            continue
        files.add(path.name)
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module:
                pending.append(node.module)
            if isinstance(node, ast.Import):
                pending.extend(alias.name for alias in node.names)
    target = ROOT.parent / "terrain-world-handoff.zip"
    tmp = target.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(files):
            assert name.endswith(".py") or name in (
                "requirements.txt",
                "player.html",
                "soil.html",
                "migration.html",
                "sediments.template.html",
            )
            z.write(ROOT / name, "experiments/" + name)
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        for name in files:
            assert z.read("experiments/" + name) == (ROOT / name).read_bytes()
    tmp.replace(target)
    print(target, len(files), target.stat().st_size)


if __name__ == "__main__":
    package()
