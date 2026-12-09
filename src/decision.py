"""Classify what is currently visible inside the watch zone."""

from .classes import HUMAN, LIVESTOCK, WILD

CLEAR = "CLEAR"
LIVESTOCK_PRESENT = "LIVESTOCK"
PERSON_PRESENT = "PERSON"
WILDLIFE = "WILDLIFE"
WILDLIFE_WITH_PERSON = "WILDLIFE + PERSON"
WILDLIFE_STATUSES = {WILDLIFE, WILDLIFE_WITH_PERSON}


def decide(confirmed):
    """Return a review status and the reason shown alongside the frame."""
    if HUMAN in confirmed and WILD in confirmed:
        return WILDLIFE_WITH_PERSON, "Wildlife and a person in the watch zone"
    if WILD in confirmed:
        return WILDLIFE, "Wildlife in the watch zone"
    if HUMAN in confirmed:
        return PERSON_PRESENT, "Person in the watch zone"
    if LIVESTOCK in confirmed:
        return LIVESTOCK_PRESENT, "Livestock in the watch zone"
    return CLEAR, "No confirmed activity in the watch zone"
