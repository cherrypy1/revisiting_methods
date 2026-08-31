DOUBLE_LAYER_SWEEP = [[f"d{i}"] for i in range(5)]
SINGLE_LAYER_SWEEP = [[f"s{i}"] for i in range(20)]

REFERENCE_LAYER_SETS = [
    ["d2"],
    ["d3"],
    ["d4"],
    ["d4", "s1"],
    ["d4", "s2"],
    ["s0", "s1", "s2"],
    ["s4", "s5"],
    ["d3", "d4", "s1", "s2"],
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

DENSE_LAYER_SETS = [
    ["d2", "d3", "d4"],
    ["d0..4"],
    ["s0..4"],
    ["s4..8"],
    ["s8..12"],
    ["s12..19"],
    ["d2", "d3", "d4", "s0..4"],
    ["d2", "d3", "d4", "s4..8"],
    ["d0..4", "s0..4"],
    ["d0..4", "s0..19"],
]


BASE_PARAMS = {
    "height": 1024,
    "width": 1024,
    "num_inference_steps": 30,
    "guidance_scale": 4.5,
}

SWEEPS = [
    {
        "name": "double_layers_x_sag_scale",
        "row": ("sag_applied_layers", DOUBLE_LAYER_SWEEP),
        "col": ("sag_scale", [0.0, 0.5, 0.75, 1.0, 1.5]),
        "fixed": {
            "guidance_scale": 4.5,
            "sag_blur_sigma": 1.0,
            "sag_mask_threshold": 1.0,
        },
    },
    {
        "name": "single_layers_x_sag_scale",
        "row": ("sag_applied_layers", SINGLE_LAYER_SWEEP),
        "col": ("sag_scale", [0.0, 0.5, 0.75, 1.0]),
        "fixed": {
            "guidance_scale": 4.5,
            "sag_blur_sigma": 1.0,
            "sag_mask_threshold": 1.0,
        },
    },
    {
        "name": "reference_layers_x_sigma",
        "row": ("sag_applied_layers", REFERENCE_LAYER_SETS),
        "col": ("sag_blur_sigma", [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]),
        "fixed": {
            "guidance_scale": 4.5,
            "sag_scale": 0.75,
            "sag_mask_threshold": 1.0,
        },
    },
    {
        "name": "guidance_x_sag_scale",
        "row": ("guidance_scale", [3.0, 4.0, 4.5, 5.0, 5.5, 6.0]),
        "col": ("sag_scale", [0.0, 0.5, 0.75, 1.0, 1.5]),
        "fixed": {
            "sag_blur_sigma": 1.0,
            "sag_mask_threshold": 1.0,
            "sag_applied_layers": ["d2"],
        },
    },
    {
        "name": "wide_layer_ranges_x_sag_scale",
        "row": ("sag_applied_layers", WIDE_LAYER_SETS),
        "col": ("sag_scale", [0.0, 0.5, 0.75]),
        "fixed": {
            "guidance_scale": 4.5,
            "sag_blur_sigma": 1.0,
            "sag_mask_threshold": 1.0,
        },
    },
    {
        "name": "dense_layers_x_sag_scale",
        "row": ("sag_applied_layers", DENSE_LAYER_SETS),
        "col": ("sag_scale", [0.0, 0.75, 1.0, 1.5, 2.0]),
        "fixed": {
            "guidance_scale": 4.5,
            "sag_blur_sigma": 3.0,
            "sag_mask_threshold": 1.0,
        },
    },
    {
        "name": "dense_layers_x_blur",
        "row": ("sag_applied_layers", DENSE_LAYER_SETS),
        "col": ("sag_blur_sigma", [1.0, 2.0, 3.0, 5.0, 8.0, 10.0]),
        "fixed": {
            "guidance_scale": 4.5,
            "sag_scale": 1.0,
            "sag_mask_threshold": 1.0,
        },
    },
    {
        "name": "mask_threshold_x_blur",
        "row": ("sag_mask_threshold", [0.6, 0.8, 1.0, 1.2, 1.4]),
        "col": ("sag_blur_sigma", [1.0, 2.0, 3.0, 5.0, 8.0]),
        "fixed": {
            "guidance_scale": 4.5,
            "sag_applied_layers": ["d2", "d3", "d4", "s0..4"],
            "sag_scale": 1.0,
        },
    },
    {
        "name": "dense_layers_guidance_x_scale",
        "row": ("guidance_scale", [3.5, 4.0, 4.5, 5.0, 5.5]),
        "col": ("sag_scale", [0.0, 0.75, 1.0, 1.5, 2.0]),
        "fixed": {
            "sag_applied_layers": ["d2", "d3", "d4", "s0..4"],
            "sag_blur_sigma": 3.0,
            "sag_mask_threshold": 0.8,
        },
    },
]

FINALS = [
    {
        "label": "d2 / 0.75 / sigma 1",
        "guidance_scale": 4.5,
        "sag_applied_layers": ["d2"],
        "sag_scale": 0.75,
        "sag_blur_sigma": 1.0,
        "sag_mask_threshold": 1.0,
    },
    {
        "label": "d2+d3+d4 / 1.0 / sigma 3",
        "guidance_scale": 4.5,
        "sag_applied_layers": ["d2", "d3", "d4"],
        "sag_scale": 1.0,
        "sag_blur_sigma": 3.0,
        "sag_mask_threshold": 1.0,
    },
    {
        "label": "d2+d3+d4+s0..4 / 1.0",
        "guidance_scale": 4.5,
        "sag_applied_layers": ["d2", "d3", "d4", "s0..4"],
        "sag_scale": 1.0,
        "sag_blur_sigma": 3.0,
        "sag_mask_threshold": 1.0,
    },
    {
        "label": "d2+d3+d4+s0..4 / threshold 0.8",
        "guidance_scale": 4.5,
        "sag_applied_layers": ["d2", "d3", "d4", "s0..4"],
        "sag_scale": 1.0,
        "sag_blur_sigma": 3.0,
        "sag_mask_threshold": 0.8,
    },
    {
        "label": "d0..4+s0..4 / 1.0 / sigma 3",
        "guidance_scale": 4.5,
        "sag_applied_layers": ["d0..4", "s0..4"],
        "sag_scale": 1.0,
        "sag_blur_sigma": 3.0,
        "sag_mask_threshold": 1.0,
    },
]


def get_params():
    return BASE_PARAMS, SWEEPS


def get_finals():
    return FINALS
