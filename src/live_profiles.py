"""Operating presets shared by the dashboard, command line and benchmarks."""

PRESETS: dict[str, dict[str, int | float]] = {
    "Balanced": {"sample_fps": 5, "preview_fps": 2, "preview_width": 960, "jpeg_quality": 80,
                 "decoder_threads": 2, "replay_decoder_threads": 2},
    "Low power": {"sample_fps": 3, "preview_fps": 2, "preview_width": 640, "jpeg_quality": 76,
                  "decoder_threads": 2, "replay_decoder_threads": 1,
                  "max_crop_fps": 1.5, "crop_size": 512},
}


def apply_preset(cfg, name):
    cfg["live"].update(PRESETS[name], overlay="markers", image_size=416)
    cfg["detector"]["threads"] = 2
