"""Check that each cited source really contains the wording of the claim; move it if not.

The model sometimes writes a correct sentence but puts the wrong source number on it. Answers
here mostly reuse the documents' wording, so counting shared word pairs is enough to spot that.
No extra LLM call. It cannot judge heavily reworded claims, so it leaves those alone.
"""
import re

CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
MIN_SUPPORT = 0.5   # a replacement source must contain at least half of the claim's word pairs
MIN_GAP = 0.25      # ... and clearly more of them than the source the model cited


def word_pairs(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return set(zip(words, words[1:]))


def fix_citations(answer, source_texts):
    """source_texts[0] is source [1]. Returns (new_answer, [(old_numbers, new_number)])."""
    sources = [word_pairs(t) for t in source_texts]
    changes, parts, end = [], [], 0
    for match in CITATION_RE.finditer(answer):
        claim = answer[end:match.start()]  # the text since the previous citation
        pairs = word_pairs(claim)
        cited = [int(n) for n in match.group(1).split(",")]
        marker = match.group(0)
        if len(pairs) >= 4 and sources:
            support = [len(pairs & s) / len(pairs) for s in sources]
            best = max(range(len(support)), key=support.__getitem__)
            current = max((support[n - 1] for n in cited if 1 <= n <= len(sources)), default=0.0)
            if support[best] >= MIN_SUPPORT and support[best] - current >= MIN_GAP:
                marker = f"[{best + 1}]"
                changes.append((cited, best + 1))
        parts += [claim, marker]
        end = match.end()
    return "".join(parts) + answer[end:], changes
