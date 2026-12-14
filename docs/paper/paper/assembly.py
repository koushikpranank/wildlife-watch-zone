"""Shared section order and exhibit placement for both manuscript formats."""
from . import content as C


def paragraphs(builder, items):
    for item in items:
        builder.body(item)


def subsections(builder, sections):
    for name, items in sections.items():
        builder.heading(name, level=2)
        paragraphs(builder, items)


def assemble(builder):
    builder.heading("I. INTRODUCTION")
    paragraphs(builder, C.INTRO)
    builder.heading("II. RELATED WORK")
    subsections(builder, C.RELATED)
    builder.heading("III. PROPOSED METHOD")
    builder.body(C.METHOD_INTRO)
    builder.figure(1)
    subsections(builder, C.METHOD)
    for name, steps in C.ALGORITHM:
        builder.heading(name, level=2)
        builder.algorithm(steps)
    builder.heading("IV. DATASET DESCRIPTION")
    paragraphs(builder, C.DATASET)
    builder.figure(2)
    builder.figure(3)
    builder.figure(4)
    builder.heading("A. Dataset Composition", level=2)
    builder.table(1)
    builder.heading("V. EXPERIMENTAL SETUP")
    paragraphs(builder, C.SETUP)
    builder.heading("VI. EXPERIMENTAL RESULTS")
    paragraphs(builder, C.RESULTS[:3])
    builder.table(2)
    builder.figure(5)
    paragraphs(builder, C.RESULTS[3:])
    builder.table(3)
    builder.heading("VII. DISCUSSION")
    builder.body(C.DISCUSSION[0])
    builder.figure(6)
    paragraphs(builder, C.DISCUSSION[1:])
    for name, items in (
        ("VIII. LIMITATIONS", C.LIMITATIONS),
        ("IX. FUTURE WORK", C.FUTURE),
        ("X. CONCLUSION", C.CONCLUSION),
    ):
        builder.heading(name)
        paragraphs(builder, items)
    builder.heading("REFERENCES")
    for number, entry in enumerate(C.REFERENCES, 1):
        builder.reference(number, *entry)
