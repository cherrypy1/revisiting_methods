INF_SIGMA = 9_999_999.0

DOUBLE_LAYER_SWEEP = [[f"d{i}"] for i in range(5)]
SINGLE_LAYER_SWEEP = [[f"s{i}"] for i in range(20)]
D4_PLUS_SINGLE_S_SWEEP = [["d4", f"s{i}"] for i in range(20)]

REFERENCE_LAYER_SETS = [
    ["d4"],
    ["s2"],
    ["d4", "s1"],
    ["d4", "s2"],
    ["d4", "s3"],
    ["d4", "s4"],
    ["d4", "s5"],
    ["s4", "s5"],
    ["s2", "s4", "s5"],
]

D4_PLUS_S_WINDOWS = [
    ["d4"],
    ["d4", "s0"],
    ["d4", "s1"],
    ["d4", "s2"],
    ["d4", "s0", "s1", "s2"],
    ["d4", "s3", "s4", "s5"],
    ["d4", "s4", "s5"],
    ["d4", "s4", "s5", "s6"],
    ["d4", "s8", "s9", "s10"],
    ["d4", "s12", "s13", "s14"],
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
    "guidance_scale": 4.0,
}
OLD = [
    {
        "name": "double_layers_x_seg_scale",
        "row": ("seg_applied_layers", DOUBLE_LAYER_SWEEP),
        "col": ("seg_scale", [0.0, 1.0, 2.0, 3.0, 4.0]),
        "fixed": {
            "guidance_scale": 4.0,
            "seg_blur_sigma": 10.0,
        },
    },
    {
        "name": "single_layers_x_seg_scale",
        "row": ("seg_applied_layers", SINGLE_LAYER_SWEEP),
        "col": ("seg_scale", [0.0, 1.5, 3.0, 4.5]),
        "fixed": {
            "guidance_scale": 4.0,
            "seg_blur_sigma": 10.0,
        },
    },
        {
        "name": "d4_plus_single_s_x_seg_scale",
        "row": ("seg_applied_layers", D4_PLUS_SINGLE_S_SWEEP),
        "col": ("seg_scale", [1.5, 2.0, 2.5, 3.0]),
        "fixed": {
            "guidance_scale": 4.0,
            "seg_blur_sigma": 10.0,
        },
    },
    {
        "name": "d4_plus_s_windows_x_sigma",
        "row": ("seg_applied_layers", D4_PLUS_S_WINDOWS),
        "col": ("seg_blur_sigma", [3.0, 5.0, 10.0, INF_SIGMA]),
        "fixed": {
            "guidance_scale": 4.0,
            "seg_scale": 2.5,
        },
    },
    {
        "name": "guidance_x_seg_scale",
        "row": ("guidance_scale", [3.0, 4.0, 4.5, 5.0, 5.5]),
        "col": ("seg_scale", [0.0, 1.5, 3.0, 4.5]),
        "fixed": {
            "seg_blur_sigma": 10.0,
            "seg_applied_layers": ["d4", "s1"],
        },
    },
    {
        "name": "wide_layer_ranges_x_seg_scale",
        "row": ("seg_applied_layers", WIDE_LAYER_SETS),
        "col": ("seg_scale", [0.0, 1.0, 2.0, 3.0]),
        "fixed": {
            "guidance_scale": 4.0,
            "seg_blur_sigma": 10.0,
        },
    },

]
SWEEPS = [
    {
        "name": "guidance_x_seg_scale",
        "row": ("guidance_scale", [3.0, 4.0]),
        "col": ("seg_scale", [0.0, 1.5, 2.0, 3.0]),
        "fixed": {
            "seg_blur_sigma": 10.0,
            "seg_applied_layers": ["d4", "s2"],
        },
    },

]

FINALS = [
    {
        "label": "d4 / 2.5 / sigma 10",
        "guidance_scale": 4.0,
        "seg_applied_layers": ["d4"],
        "seg_scale": 2.5,
        "seg_blur_sigma": 10.0,
    },
    {
        "label": "d4+s1 / 2.5 / sigma 10",
        "guidance_scale": 4.0,
        "seg_applied_layers": ["d4", "s1"],
        "seg_scale": 2.5,
        "seg_blur_sigma": 10.0,
    },
    {
        "label": "d4+s2 / 2.5 / sigma 10",
        "guidance_scale": 4.0,
        "seg_applied_layers": ["d4", "s2"],
        "seg_scale": 2.5,
        "seg_blur_sigma": 10.0,
    },
    {
        "label": "d4+s0+s1+s2 / 2.5",
        "guidance_scale": 4.0,
        "seg_applied_layers": ["d4", "s0", "s1", "s2"],
        "seg_scale": 2.5,
        "seg_blur_sigma": 10.0,
    },
    {
        "label": "d4+s4+s5 / 2.5",
        "guidance_scale": 4.0,
        "seg_applied_layers": ["d4", "s4", "s5"],
        "seg_scale": 2.5,
        "seg_blur_sigma": 10.0,
    },
]


def get_params():
    return BASE_PARAMS, SWEEPS


def get_finals():
    return FINALS
