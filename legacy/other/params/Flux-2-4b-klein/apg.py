BASE_PARAMS = {
    "height": 1024,
    "width": 1024,
    "num_inference_steps": 30,
    "guidance_scale": 5.5,
    "use_apg": True,
    "apg_eta": 0.0,
    # 0.0 disables norm clipping. Small positive radii from SDXL-scale APG
    # over-clip Flux2 packed latents and collapse toward an under-guided branch.
    "apg_step_radius": 0.0,
    "apg_momentum": -0.5,
}

OLD = [


]
SWEEPS = [
    {
        "name": "scale_x_radius_flux_high",
        "row": ("guidance_scale", [7.0, 8.0, 10.0, 12.0, 15.0]),
        "col": ("apg_step_radius", [0.0, 100.0, 200.0, 400.0, 800.0, 1200.0]),
        "fixed": {
            "use_apg": True,
            "apg_eta": 0.0,
            "apg_momentum": -0.5,
        },
    },
    {
        "name": "eta_x_momentum",
        "row": ("apg_eta", [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]),
        "col": ("apg_momentum", [-0.75, -0.5, -0.25, 0.0, 0.25]),
        "fixed": {
            "use_apg": True,
            "guidance_scale": 7.0,
            "apg_step_radius": 0.0,
        },
    },
    {
        "name": "radius_x_momentum",
        "row": ("apg_step_radius", [0.0, 50.0, 100.0, 200.0, 400.0, 800.0]),
        "col": ("apg_momentum", [-0.75, -0.5, -0.25, 0.0]),
        "fixed": {
            "use_apg": True,
            "guidance_scale": 7.0,
            "apg_eta": 0.0,
        },
    },
]

FINALS = [
    {
        "label": "scale 5.5 no clip beta -0.5",
        "guidance_scale": 5.5,
        "use_apg": True,
        "apg_eta": 0.0,
        "apg_step_radius": 0.0,
        "apg_momentum": -0.5,
    },
    {
        "label": "scale 5 no clip beta -0.5",
        "guidance_scale": 5.0,
        "use_apg": True,
        "apg_eta": 0.0,
        "apg_step_radius": 0.0,
        "apg_momentum": -0.5,
    },
    {
        "label": "scale 6 no clip beta -0.5",
        "guidance_scale": 6.0,
        "use_apg": True,
        "apg_eta": 0.0,
        "apg_step_radius": 0.0,
        "apg_momentum": -0.5,
    },
    {
        "label": "scale 5.5 r200 beta -0.5",
        "guidance_scale": 5.5,
        "use_apg": True,
        "apg_eta": 0.0,
        "apg_step_radius": 200.0,
        "apg_momentum": -0.5,
    },
    {
        "label": "scale 7 r400 beta -0.5",
        "guidance_scale": 7.0,
        "use_apg": True,
        "apg_eta": 0.0,
        "apg_step_radius": 400.0,
        "apg_momentum": -0.5,
    },
]


def get_params():
    return BASE_PARAMS, SWEEPS


def get_finals():
    return FINALS
