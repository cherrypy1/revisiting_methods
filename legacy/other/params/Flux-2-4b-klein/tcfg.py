BASE_PARAMS = {
    "height": 1024,
    "width": 1024,
    "num_inference_steps": 30,
    "guidance_scale": 5.0,
    "use_tcfg": True,
    "tcfg_rank": 1,
}

SWEEPS = [
    {
        "name": "scale_x_rank",
        "row": ("guidance_scale", [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        "col": ("tcfg_rank", [1, 2]),
        "fixed": {
            "use_tcfg": True,
            "num_inference_steps": 30,
        },
    },
    {
        "name": "steps_x_scale",
        "row": ("num_inference_steps", [20, 25, 30, 40, 50]),
        "col": ("guidance_scale", [3.0, 4.0, 5.0, 6.0, 7.0]),
        "fixed": {
            "use_tcfg": True,
            "tcfg_rank": 1,
        },
    },
    {
        "name": "fine_mid_scale",
        "row": ("guidance_scale", [4.0, 4.5, 5.0, 5.5, 6.0, 6.5]),
        "col": ("tcfg_rank", [1, 2]),
        "fixed": {
            "use_tcfg": True,
            "num_inference_steps": 30,
        },
    },
    {
        "name": "high_scale_stress",
        "row": ("guidance_scale", [7.0, 8.0, 9.0, 10.0, 12.0]),
        "col": ("tcfg_rank", [1, 2]),
        "fixed": {
            "use_tcfg": True,
            "num_inference_steps": 30,
        },
    },
]

FINALS = [
    {
        "label": "rank 1 / scale 4",
        "guidance_scale": 4.0,
        "num_inference_steps": 30,
        "use_tcfg": True,
        "tcfg_rank": 1,
    },
    {
        "label": "rank 1 / scale 5",
        "guidance_scale": 5.0,
        "num_inference_steps": 30,
        "use_tcfg": True,
        "tcfg_rank": 1,
    },
    {
        "label": "rank 1 / scale 6",
        "guidance_scale": 6.0,
        "num_inference_steps": 30,
        "use_tcfg": True,
        "tcfg_rank": 1,
    },
    {
        "label": "rank 1 / scale 7",
        "guidance_scale": 7.0,
        "num_inference_steps": 30,
        "use_tcfg": True,
        "tcfg_rank": 1,
    },
    {
        "label": "rank 2 / scale 5",
        "guidance_scale": 5.0,
        "num_inference_steps": 30,
        "use_tcfg": True,
        "tcfg_rank": 2,
    },
]


def get_params():
    return BASE_PARAMS, SWEEPS


def get_finals():
    return FINALS
