"""The three object classes used by the whole system."""

HUMAN = "human"
LIVESTOCK = "livestock"
WILD = "wild_animal"
UNKNOWN = "unknown"

CLASSES = [HUMAN, LIVESTOCK, WILD]

LABELS = {
    HUMAN: "Human",
    LIVESTOCK: "Livestock",
    WILD: "Wild animal",
    UNKNOWN: "Unknown",
}

# BGR colours for OpenCV drawing
COLORS = {
    HUMAN: (60, 180, 75),
    LIVESTOCK: (20, 160, 230),
    WILD: (40, 40, 220),
    UNKNOWN: (150, 150, 150),
}


def map_detection(name, class_map):
    """Map a detector label such as 'cow' to human / livestock / wild_animal."""
    name = str(name).lower().strip()
    for target, names in class_map.items():
        if name in [str(x).lower() for x in names]:
            return target
    return UNKNOWN
