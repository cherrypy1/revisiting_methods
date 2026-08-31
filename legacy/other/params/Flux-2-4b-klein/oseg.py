INF_SIGMA = 9_999_999.0

DOUBLE_LAYER_SWEEP = [[f"d{i}"] for i in range(5)]
SINGLE_LAYER_SWEEP = [[f"s{i}"] for i in range(5)]

REFERENCE_LAYER_SETS = [
    ["s1"],
    ["s2"],
    ["s4"],
    ["s2", "s4"],
    ["s4", "s5"],
    ["s1", "s2"],
]

WIDE_LAYER_SETS = [
    ["d0..4"],
    ["s0..4"],
    ["s4..8"],
    ["s8..12"],
    ["s12..19"],
    ["d0..4", "s0..4"],
    ["d0..4", "s4..8"],
]


BASE_PARAMS = {
    "height": 1024,
    "width": 1024,
    "num_inference_steps": 30,
    "guidance_scale": 5.0,
    "seg_scale": 0.0,
}

OLD = [
    {
        "name": "double_layers_x_oseg_scale",
        "row": ("seg_applied_layers", DOUBLE_LAYER_SWEEP),
        "col": ("oseg_scale", [0.0, 0.5, 0.75, 1.0, 1.5]),
        "fixed": {
            "guidance_scale": 4.0,
            "seg_scale": 0.0,
            "seg_blur_sigma": 5.0,
        },
    },
    {
        "name": "single_layers_x_oseg_scale",
        "row": ("seg_applied_layers", SINGLE_LAYER_SWEEP),
        "col": ("oseg_scale", [0.0, 0.5, 0.75, 1.0]),
        "fixed": {
            "guidance_scale": 4.0,
            "seg_scale": 0.0,
            "seg_blur_sigma": 5.0,
        },
    },
    {
        "name": "wide_layer_ranges_x_oseg_scale",
        "row": ("seg_applied_layers", WIDE_LAYER_SETS),
        "col": ("oseg_scale", [0.0, 0.25, 0.5, 1.0]),
        "fixed": {
            "guidance_scale": 3.0,
            "seg_scale": 0.0,
            "seg_blur_sigma": 5.0,
        },
    },
    {
        "name": "reference_layers_x_sigma",
        "row": ("seg_applied_layers", REFERENCE_LAYER_SETS),
        "col": ("seg_blur_sigma", [1.0, 3.0, 5.0, 10.0, 15.0, INF_SIGMA]),
        "fixed": {
            "guidance_scale": 3.0,
            "seg_scale": 0.0,
            "oseg_scale": 0.5,
        },
    },
]

SWEEPS = [
    {
        "name": "reference_layers_x_sigma",
        "row": ("seg_applied_layers", REFERENCE_LAYER_SETS),
        "col": ("oseg_scale", [0.0, 0.75]),
        "fixed": {
            "guidance_scale": 4.0,
            "seg_scale": 0.0,
            "seg_blur_sigma": 5.0,
        },
    },

]

FINALS = [
    {
        "label": "s4+s5 / 0.5 / sigma 5",
        "guidance_scale": 3.0,
        "seg_applied_layers": ["s4", "s5"],
        "seg_scale": 0.0,
        "oseg_scale": 0.5,
        "seg_blur_sigma": 5.0,
    },
    {
        "label": "s4+s5 / 0.5 / sigma 10",
        "guidance_scale": 3.0,
        "seg_applied_layers": ["s4", "s5"],
        "seg_scale": 0.0,
        "oseg_scale": 0.5,
        "seg_blur_sigma": 10.0,
    },
    {
        "label": "d4+s1 / 0.5 / sigma 5",
        "guidance_scale": 3.0,
        "seg_applied_layers": ["d4", "s1"],
        "seg_scale": 0.0,
        "oseg_scale": 0.5,
        "seg_blur_sigma": 5.0,
    },
    {
        "label": "d4+s2 / 0.75 / sigma 5",
        "guidance_scale": 3.0,
        "seg_applied_layers": ["d4", "s2"],
        "seg_scale": 0.0,
        "oseg_scale": 0.75,
        "seg_blur_sigma": 5.0,
    },
    {
        "label": "d3+d4+s4+s5 / 0.5",
        "guidance_scale": 3.0,
        "seg_applied_layers": ["d3", "d4", "s4", "s5"],
        "seg_scale": 0.0,
        "oseg_scale": 0.5,
        "seg_blur_sigma": 5.0,
    },
]


def get_params():
    return BASE_PARAMS, SWEEPS


def get_finals():
    return FINALS
