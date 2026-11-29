from prepare_expanded_simulation import default_camera, default_tissue, scene_from_parts


def build_scenes(config):
    scenes = [scene_from_parts("static_relative", default_camera(), default_tissue(), ["static_static"])]
    for index, item in enumerate(config["camera_unit_tests"]):
        camera = default_camera(item["primitive"], item["temporal_pattern"])
        camera.update({key: item[key] for key in ["translation_mm", "rotation_deg"]})
        scenes.append(scene_from_parts(f"camera_{index:02d}_{item['primitive']}_{item['temporal_pattern']}", camera, default_tissue(), ["camera_only"]))
    for item in config["tissue_unit_tests"]:
        tissue = default_tissue(item["cause"], item["amplitude_mm"])
        scenes.append(scene_from_parts(f"tissue_{item['cause']}", default_camera(), tissue, ["tissue_only"]))
    for tissue_name in config["core"]["tissue_classes"]:
        for camera_name in config["core"]["camera_classes"]:
            for amplitude in config["core"]["amplitudes_mm"]:
                scene_id = f"core_{tissue_name}_{camera_name}_{amplitude:.1f}mm"
                scenes.append(scene_from_parts(
                    scene_id, default_camera(camera_name), default_tissue(tissue_name, amplitude),
                    ["camera_only", "tissue_only", "both"],
                ))
    relation_tissue = {
        "R0_independent": "peristalsis",
        "R1_camera_driven_by_tissue": "respiration",
        "R2_camera_drives_tissue": "local_push",
        "R3_camera_follows_tissue": "peristalsis",
        "R4_same_frequency": "respiration",
    }
    relation_camera = {
        "R0_independent": "mixed",
        "R1_camera_driven_by_tissue": "rcm",
        "R2_camera_drives_tissue": "mixed",
        "R3_camera_follows_tissue": "orbit",
        "R4_same_frequency": "lateral",
    }
    for relation in config["related_relations"]:
        camera = default_camera(relation_camera[relation])
        camera["relation"] = relation
        tissue = default_tissue(relation_tissue[relation], 3.0)
        tissue["relation"] = relation
        scenes.append(scene_from_parts(f"related_{relation}", camera, tissue, ["camera_only", "tissue_only", "both"]))
    for pattern in config["temporal_patterns"]:
        camera = default_camera("mixed", pattern)
        tissue = default_tissue("centerline_shift", 3.0)
        scenes.append(scene_from_parts(f"temporal_{pattern}", camera, tissue, ["camera_only", "tissue_only", "both"]))
    for causes in config["multi_cause_cases"]:
        tissue = default_tissue("multi", 2.0)
        tissue["causes"] = [default_tissue(cause, 2.0 if cause != "local_push" else 4.0) for cause in causes]
        scenes.append(scene_from_parts("multi_" + "_".join(causes), default_camera("mixed"), tissue, ["camera_only", "tissue_only", "both"]))
    for fraction in config["static_fraction_targets"]:
        tissue = default_tissue("peristalsis", 2.0)
        tissue["static_fraction_target"] = fraction
        scenes.append(scene_from_parts(f"static_fraction_{fraction:.2f}", default_camera("mixed"), tissue, ["camera_only", "tissue_only", "both"]))
    for amplitude in config["amplitude_cases_mm"]:
        scenes.append(scene_from_parts(
            f"amplitude_peristalsis_{amplitude:.1f}mm", default_camera("lateral"),
            default_tissue("peristalsis", amplitude), ["camera_only", "tissue_only", "both"],
        ))
    for imaging in config["imaging_cases"]:
        scene = scene_from_parts(f"imaging_{imaging}", default_camera("mixed"), default_tissue("peristalsis", 2.0), ["camera_only", "tissue_only", "both"])
        scene["imaging"] = imaging
        scenes.append(scene)
    for ambiguity in config["ambiguity_cases"]:
        if ambiguity == "S1_global_rigid_vs_inverse_camera":
            camera, tissue = default_camera("optical"), default_tissue("global_rigid", 3.0)
        elif ambiguity == "S2_same_frequency":
            camera, tissue = default_camera("lateral", "periodic"), default_tissue("respiration", 3.0)
            camera["relation"] = tissue["relation"] = "R4_same_frequency"
        elif ambiguity == "S3_pure_rotation_deformation":
            camera, tissue = default_camera("yaw_pitch"), default_tissue("centerline_shift", 3.0)
        else:
            camera, tissue = default_camera("mixed"), default_tissue("local_push", 4.0)
            camera["relation"] = tissue["relation"] = "R2_camera_drives_tissue"
        scene = scene_from_parts(f"ambiguity_{ambiguity}", camera, tissue, ["camera_only", "tissue_only", "both"])
        scene["ambiguity"] = ambiguity
        scenes.append(scene)
    return scenes
