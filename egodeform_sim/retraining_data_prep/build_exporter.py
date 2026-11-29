from pathlib import Path
r=Path(__file__).parent
old=r.parents[1]/'mia-validation-20261121/validation/prepare_training_pairs_v2.py'
s=old.read_text(encoding='utf8')
s=s.replace('    if "static_fraction_target" in tissue:\n        raise ValueError("Static-fraction vertex freezing is not implemented by deform_points; anchor export is unverified")\n','')
s=s.replace('    if frozen:\n        vertex_static = np.ones(len(rest), dtype=bool)\n    else:\n        max_disp = vertex_max_displacement(rest, tissue, frames, fps)\n        vertex_static = max_disp <= ANCHOR_MM','''    extras = job["training_extra_sha256"]
    for name, digest in extras.items():
        if hashlib.sha256((sequence/name).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed original-1024-frame static vertex target: "+name)
    vertex_static = np.load(sequence / "vertex_static.npy")
    if vertex_static.dtype != np.bool_ or vertex_static.shape != (len(rest),):
        raise ValueError("Invalid vertex static mask")
    stored_vertices = np.load(sequence / "vertices.npy", mmap_mode="r")
    ids = np.load(sequence / "vertex_frame_ids.npy")
    lookup = {int(fid): i for i, fid in enumerate(ids)}''')
s=s.replace('rebuilt = frame_positions(rest, tissue, pair_index, fps)','rebuilt = stored_vertices[lookup[pair_index]]')
s=s.replace('current_vertices = frame_positions(rest, tissue, pair_index, fps)','current_vertices = stored_vertices[lookup[pair_index]]')
s=s.replace('        "anchor_threshold_mm": ANCHOR_MM,','''        "anchor_threshold_mm": ANCHOR_MM,
        "mesh_id": job["mesh_id"],
        "mesh_sha256": job["mesh_sha256"],
        "source_anatomy_id": job["source_anatomy_id"],
        "training_extra_sha256": extras,
        "vertex_static_source": job["anchor_definition"],''')
(r/'prepare_training_pairs_corrected.py').write_text(s,encoding='utf8')
print('exporter generated',len(s))
