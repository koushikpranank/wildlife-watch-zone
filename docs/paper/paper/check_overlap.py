"""Identify shared sequences of eight or more words in local source files."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import re

from . import content as c
from .exhibits import FIGURES, TABLES

PARTS = [c.ABSTRACT, *c.INTRO, c.METHOD_INTRO, *c.DATASET, *c.SETUP, *c.RESULTS,
         *c.DISCUSSION, *c.LIMITATIONS, *c.FUTURE, *c.CONCLUSION,
         *(p for group in (c.RELATED, c.METHOD) for section in group.values() for p in section),
         *(line for _, steps in c.ALGORITHM for line in steps),
         *(caption for _,caption in FIGURES.values()),
         *(table[0] for table in TABLES.values())]
def tokens(text):
    text = re.sub(r"https?://[^\s)]+|\[\d+\]", "", text.lower())
    return re.findall(r"[a-z\d]+",text)

def matching_spans(target, words, minimum=8):
    index = defaultdict(list)
    for start in range(len(words) - minimum + 1):
        index[tuple(words[start:start + minimum])].append(start)
    hits = set()
    for part in target:
        for position in range(len(part) - minimum + 1):
            prefix = tuple(part[position:position + minimum])
            for start in index.get(prefix, []):
                if position and start and part[position - 1] == words[start - 1]:
                    continue
                length = minimum
                while (position + length < len(part) and start + length < len(words)
                       and part[position + length] == words[start + length]):
                    length += 1
                hits.add((length, " ".join(part[position:position + length])))
    return sorted(hits, reverse=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    target = [tokens(part) for part in PARTS]
    print(f"Compared {sum(map(len, target))} normalized tokens from {len(target)} "
          f"manuscript blocks against {len(args.sources)} source files.")
    count = 0
    for source in args.sources:
        hits = matching_spans(target, tokens(source.read_text(encoding="utf-8")))
        count += len(hits)
        for length, phrase in hits:
            print(f"{source.name}: {length} tokens | {phrase}")
    print(f"{count} source-and-span matches at eight or more normalized tokens.")


if __name__ == "__main__":
    main()
