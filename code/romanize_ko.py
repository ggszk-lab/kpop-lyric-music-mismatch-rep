"""
Romanize Hangul with the Revised Romanization of Korean, syllable by syllable.

Used for the Korean labels in Figure 2, following the convention of the paper:
each written syllable is romanized on its own (no sound changes across syllables),
and syllables are joined by hyphens. Characters other than Hangul are kept as is.
Examples: 우리가 -> u-ri-ga, 살아가 -> sal-a-ga, 했다면 -> haet-da-myeon

Usage:
  from romanize_ko import romanize
  romanize("우|리가")   # -> "u|ri-ga"
  python code/romanize_ko.py 우리가 살아가
"""

import re
import sys

# initial consonants (19)
INITIAL = ["g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "", "j", "jj", "ch", "k", "t", "p", "h"]
# vowels (21)
MEDIAL = ["a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae", "oe", "yo",
          "u", "wo", "we", "wi", "yu", "eu", "ui", "i"]
# final consonants (28, 0 = none): RR values before a pause or consonant
FINAL = ["", "k", "k", "k", "n", "n", "n", "t", "l", "k", "m", "l", "l", "l", "p", "l",
         "m", "p", "p", "t", "t", "ng", "t", "t", "k", "t", "p", "t"]

HANGUL_RUN = re.compile(r"[가-힣]+")


def syllable(ch: str) -> str:
    code = ord(ch) - 0xAC00
    i, rest = divmod(code, 21 * 28)
    m, f = divmod(rest, 28)
    return INITIAL[i] + MEDIAL[m] + FINAL[f]


def romanize(text: str) -> str:
    """Romanize each run of Hangul syllable by syllable, joining syllables with hyphens."""
    return HANGUL_RUN.sub(lambda mo: "-".join(syllable(c) for c in mo.group(0)), text)


if __name__ == "__main__":
    for w in sys.argv[1:]:
        print(w, "→", romanize(w))
