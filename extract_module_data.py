"""
Adventure Module Read-Aloud Extractor
Extracts DM narration text from Basic Fantasy RPG adventure module PDFs.

Input:  raw_data_pdf/*.pdf
Output: pipeline_output/train.jsonl  (270 pairs, 90%)
        pipeline_output/eval.jsonl   (30 pairs, 10%)

Usage:  python extract_module_data.py
"""

import fitz          # pip install pymupdf
import re
import json
import random
import os
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
PDF_DIR      = Path("raw_data_pdf")
OUT_DIR      = Path("pipeline_output")
TRAIN_FILE   = OUT_DIR / "train.jsonl"
EVAL_FILE    = OUT_DIR / "eval.jsonl"
DEBUG_FILE   = OUT_DIR / "debug_extractions.jsonl"

TARGET_TOTAL = 300        # 270 train + 30 eval
MIN_CHARS    = 160        # minimum output length
MAX_CHARS    = 1200       # maximum output length
RANDOM_SEED  = 42

# ── Instruction templates per content type ────────────────────────────────────
ENTER_TEMPLATES = [
    "The party enters {the_room}. Describe what they see.",
    "Describe the scene as the adventurers first step into {the_room}.",
    "Narrate the party's first view of {the_room}.",
    "Set the scene as the players enter {the_room}.",
    "What do the adventurers see when they push open the door to {the_room}?",
]

EXPLORE_TEMPLATES = [
    "The party is exploring {the_room}. Describe the atmosphere and details.",
    "Describe {the_room} in vivid detail for the players.",
    "Paint a picture of {the_room} for the adventurers.",
    "The players look around {the_room}. What do they notice?",
]

ENCOUNTER_TEMPLATES = [
    "The party encounters something in {the_room}. Describe the scene.",
    "Narrate what happens as the adventurers move through {the_room}.",
    "Describe the moment the party discovers what is in {the_room}.",
]

ALL_TEMPLATES = ENTER_TEMPLATES + EXPLORE_TEMPLATES + ENCOUNTER_TEMPLATES

# ── Mechanical content filters ─────────────────────────────────────────────────
# These patterns indicate stat blocks, rules text, or treasure lists -- NOT narration
MECH_PATTERNS = [
    r'\bAC\s+\d+',                    # AC 13
    r'\bHD\s+\d+',                    # HD 2
    r'#At\b',                         # #At 1
    r'\bDam\b',                       # Dam 1d6
    r'\bMv\b.*\d+',                   # Mv 60'
    r'\bHP\s+\d+',                    # HP 14
    r'\bXP\s+\d+',                    # XP 75
    r'\bML\s+\d+',                    # ML 8
    r'\bSv\s+[A-Z]',                  # Sv F2
    r'\bAB\s*[+-]\d+',                # AB +2
    r'\b\d+d\d+\b',                   # 2d6, 1d4, etc.
    r'\b\d+\s*(?:cp|sp|ep|gp)\b',    # 500 gp, 1000 sp
    r'\bFtr\s+\d+',                   # Ftr 3
    r'\bThf\s+\d+',                   # Thf 2
    r'\bMU\s+\d+',                    # MU 4
    r'\bClr\s+\d+',                   # Clr 2
    r'\bsave vs\b',                   # save vs. Paralysis
    r'\bsaving throw\b',
    r'\bmorale check\b',
    r'^\s*\d+\s+[*?]+\s*$',          # HP tick boxes like "8  ????? ???"
    r'\|',                             # table rows
    r'Roll\s+\w+\s+check',           # Roll an encounter check
    r'roll\s+on\s+the',              # roll on the table
    r'per\s+turn\b',                 # per turn
    r'\bcheck\s+once\b',
    r'random encounter',
]

MECH_RE = [re.compile(p, re.IGNORECASE) for p in MECH_PATTERNS]

def is_mechanical(text):
    """Return True if the text contains mechanical game content."""
    for pattern in MECH_RE:
        if pattern.search(text):
            return True
    return False


# ── Room header detection ──────────────────────────────────────────────────────
# Matches: "14. KOBOLD LAIR:" or "36. ROLAND'S TOWER - ADJUNCT LIBRARY:"
ROOM_HEADER_RE = re.compile(
    r'^(\d+[A-Za-z]?)\.\s+([A-Z][A-Z\s\'\-\,\/\?\&]+?):\s*(.*)$'
)

def parse_room_name(raw):
    """Clean and format a room name for use in instruction templates."""
    name = raw.strip()
    # Collapse internal whitespace
    name = re.sub(r'\s+', ' ', name)
    # Title case
    name = name.title()
    # Handle apostrophes (Roland'S -> Roland's)
    name = re.sub(r"(\w)'(\w)", lambda m: m.group(1) + "'" + m.group(2).lower(), name)
    return name


def make_instruction(room_name):
    """Generate a natural instruction for a given room name."""
    template = random.choice(ALL_TEMPLATES)
    # Determine article
    first_word = room_name.split()[0].lower()
    vowels = 'aeiou'
    article = 'an' if first_word[0] in vowels else 'a'
    the_room = f"{article} {room_name}" if not room_name.lower().startswith('the ') else room_name
    return template.format(the_room=the_room)


# ── Text cleaning ──────────────────────────────────────────────────────────────
def clean_text(text):
    """Clean extracted PDF text."""
    # Fix hyphenated line-breaks common in PDF extraction
    text = re.sub(r'-\n(\w)', r'\1', text)
    # Normalize whitespace
    text = re.sub(r'\n+', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    # Remove non-printable characters
    text = text.encode('ascii', errors='replace').decode('ascii')
    text = text.replace('?', "'")   # common PDF apostrophe artifact
    text = text.strip()
    return text


def split_into_sentences(text):
    """Split text into sentences."""
    # Split on . ! ? followed by space and capital or end of string
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    return [s.strip() for s in sentences if s.strip()]


def extract_narrative(text):
    """
    Given room body text, return only the narrative (non-mechanical) sentences.
    Stops at the first sentence that looks like a stat block, mechanical block,
    or treasure listing.
    """
    sentences = split_into_sentences(text)
    narrative = []

    # Hard-stop triggers: once these appear, cut everything after
    HARD_STOP_RE = re.compile(
        r'\b(?:AC|HD|#At|AB|ML|XP|Sv|Mv)\s*[\d+-]'   # stat block
        r'|\b\d+\s*(?:cp|sp|ep|gp)\b'                  # coin amounts
        r'|\bTreasure\b'                                 # Treasure: label
        r'|\b\d+d\d+\b'                                 # dice like 2d6
        r'|\bHit\s+Dice\b'                              # Hit Dice label
        r'|\bsave\s+vs\b'                               # save vs Paralysis
        r'|\bmorale\b',                                  # morale
        re.IGNORECASE
    )

    for sent in sentences:
        # Hard stop — don't collect anything after this
        if HARD_STOP_RE.search(sent):
            break
        # Soft skip — DM meta-text, don't include but keep going
        if is_mechanical(sent):
            if narrative:
                break
            else:
                continue
        # Skip very short fragments
        if len(sent) < 30:
            continue
        # Skip DM meta-instructions and out-of-character sentences
        if re.search(
            r'read or paraphrase|read the following|game master|GM may|DM may'
            r'|your players|per expedition|check once|encounter check|player characters'
            r'|red herring|as described|Note that|remember that|keep in mind'
            r'|the GM\b|the DM\b|game terms|in fact,|it\'?s assumed|the text below'
            r'|see area \d+|see room \d+|see above|see below|\(see |area \d+\)',
            sent, re.IGNORECASE
        ):
            continue
        narrative.append(sent)

    result = ' '.join(narrative).strip()
    # Strip leading parenthetical map descriptions like "(30'x20' room, door east...)"
    result = re.sub(r'^\([\d\w\s\',\-x]+\)\s*', '', result)
    return result.strip()


# ── Per-PDF extraction ─────────────────────────────────────────────────────────
def extract_from_pdf(pdf_path):
    """
    Extract (room_name, narration_text) pairs from a single PDF.
    Returns list of (instruction, output) tuples.
    """
    doc = fitz.open(str(pdf_path))
    pairs = []

    # Collect all text page by page
    full_text = []
    for page in doc:
        page_text = page.get_text('text')
        full_text.append(page_text)

    all_text = '\n'.join(full_text)

    # Split into lines for room header detection
    lines = all_text.split('\n')

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        m = ROOM_HEADER_RE.match(line)

        if m:
            room_num  = m.group(1)
            room_name_raw = m.group(2).strip()
            rest_of_header = m.group(3).strip()  # text after the colon on the same line

            room_name = parse_room_name(room_name_raw)

            # Collect the body text: take lines until next room header or end
            body_lines = []
            if rest_of_header:
                body_lines.append(rest_of_header)

            j = i + 1
            while j < len(lines):
                next_line = lines[j].strip()
                # Stop at next room header
                if ROOM_HEADER_RE.match(next_line):
                    break
                # Stop at obvious page headers / footers (short all-caps lines)
                if re.match(r'^[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*$', next_line) and len(next_line) < 40:
                    j += 1
                    continue
                body_lines.append(next_line)
                j += 1

            body_text = ' '.join(body_lines)
            body_text = clean_text(body_text)

            # Extract narrative portion
            narration = extract_narrative(body_text)

            # Quality check
            if MIN_CHARS <= len(narration) <= MAX_CHARS:
                instruction = make_instruction(room_name)
                pairs.append({
                    "instruction": instruction,
                    "output": narration,
                    "_source": f"{pdf_path.name} room {room_num} ({room_name})"
                })

            i = j  # jump to next room
        else:
            i += 1

    doc.close()
    return pairs


# ── Also catch "read or paraphrase" blocks ─────────────────────────────────────
READ_ALOUD_TRIGGER = re.compile(
    r'read\s+or\s+paraphrase\s+the\s+following[:\s]*',
    re.IGNORECASE
)

def extract_read_aloud_blocks(pdf_path):
    """
    Secondary pass: extract text that immediately follows
    'read or paraphrase the following' markers.
    These are the most explicitly DM-voice sentences in any module.
    """
    doc = fitz.open(str(pdf_path))
    pairs = []

    all_text = clean_text('\n'.join(p.get_text('text') for p in doc))
    doc.close()

    # Split on the trigger
    chunks = READ_ALOUD_TRIGGER.split(all_text)

    for chunk in chunks[1:]:   # skip text before first trigger
        # Take the first paragraph after the trigger (up to ~500 chars or next blank)
        paragraph = chunk.strip()
        # Cut at double spacing or next room header
        paragraph = re.split(r'\s{3,}|\n{2,}', paragraph)[0].strip()
        paragraph = paragraph[:800]

        # Clean and validate
        narration = extract_narrative(paragraph)
        if MIN_CHARS <= len(narration) <= MAX_CHARS:
            # We don't have the room name here, use a generic template
            instruction = random.choice([
                "Describe the scene the party finds themselves in.",
                "The party looks around. Describe what they see.",
                "Narrate the current scene for the players.",
                "Set the scene for the adventurers.",
            ])
            pairs.append({
                "instruction": instruction,
                "output": narration,
                "_source": f"{pdf_path.name} (read-aloud block)"
            })

    return pairs


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    random.seed(RANDOM_SEED)
    OUT_DIR.mkdir(exist_ok=True)

    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"ERROR: No PDFs found in {PDF_DIR}/")
        return

    print(f"Found {len(pdf_files)} PDFs:")
    for p in pdf_files:
        print(f"  {p.name}")
    print()

    all_pairs = []

    for pdf in pdf_files:
        print(f"Processing: {pdf.name}")
        room_pairs      = extract_from_pdf(pdf)
        read_aloud_pairs = extract_read_aloud_blocks(pdf)
        combined = room_pairs + read_aloud_pairs
        print(f"  Room descriptions:  {len(room_pairs)}")
        print(f"  Read-aloud blocks:  {len(read_aloud_pairs)}")
        print(f"  Total from this PDF:{len(combined)}")
        all_pairs.extend(combined)

    print(f"\nTotal raw pairs collected: {len(all_pairs)}")

    # Deduplicate by output text
    seen = set()
    deduped = []
    for pair in all_pairs:
        key = pair['output'][:100]
        if key not in seen:
            seen.add(key)
            deduped.append(pair)

    print(f"After deduplication: {len(deduped)}")

    # Save debug file with all extractions (for review)
    with open(DEBUG_FILE, 'w', encoding='utf-8') as f:
        for pair in deduped:
            f.write(json.dumps(pair, ensure_ascii=False) + '\n')
    print(f"Debug file saved: {DEBUG_FILE}  ({len(deduped)} pairs)")

    # ── Final quality filter before sampling ──────────────────────────────────
    LEAK_RE = re.compile(
        r'\b\d+\s*(?:cp|sp|ep|gp)\b'             # coin amounts
        r'|\bAC\s+\d+'                             # AC stat
        r'|\b#At\b'                                # attack notation
        r'|\b\d+d\d+\b'                            # dice expressions
        r'|\bTreasure\s*:'                         # Treasure: label
        r'|\bHit\s+Dice\b'                        # Hit Dice label
        r'|\bsave\s+vs\b'                          # save vs
        r'|\bplayer\s+characters\b'                # DM meta-text
        r'|\bred\s+herring\b'                      # DM meta-text
        r'|\bthe\s+GM\b|\bthe\s+DM\b'            # DM meta-text
        r'|\([\d]+\'x[\d]+\''                     # map coordinates
        r'|\broom\s+#?\d+\b'                      # room number references
        r'|\bsee\s+area\s+\d+'                    # cross-references
        r'|\bsee\s+room\s+\d+'                    # cross-references
        r'|\bsee\s+(?:above|below)\b'             # cross-references
        r'|\barea\s+\d+\b'                         # area number refs
        r"|it'?s assumed"                          # DM planning text
        r'|read the following',                    # read-aloud cue (keeps the text but drops the cue line)
        re.IGNORECASE
    )

    def is_clean(pair):
        out = pair['output']
        # Must pass leak check
        if LEAK_RE.search(out):
            return False
        # Must be narrative (contain common descriptive words)
        if not re.search(r'\b(?:the|this|you|your|there|stone|door|room|wall|floor|dark|light|smell|air|old|ancient)\b', out, re.IGNORECASE):
            return False
        return True

    clean = [p for p in deduped if is_clean(p)]
    print(f"After quality filter: {len(clean)} clean pairs  (removed {len(deduped)-len(clean)} with leakage)")

    # Downsample if needed
    if len(clean) > TARGET_TOTAL:
        sampled = random.sample(clean, TARGET_TOTAL)
        print(f"Downsampled to {TARGET_TOTAL} pairs")
    else:
        sampled = clean
        print(f"Using all {len(sampled)} pairs (fewer than target {TARGET_TOTAL})")

    # Shuffle and split
    random.shuffle(sampled)
    n_eval  = max(1, len(sampled) // 10)
    n_train = len(sampled) - n_eval

    train_pairs = sampled[:n_train]
    eval_pairs  = sampled[n_train:]

    # Strip internal _source field before writing
    def clean_pair(p):
        return {"instruction": p["instruction"], "output": p["output"]}

    with open(TRAIN_FILE, 'w', encoding='utf-8') as f:
        for pair in train_pairs:
            f.write(json.dumps(clean_pair(pair), ensure_ascii=False) + '\n')

    with open(EVAL_FILE, 'w', encoding='utf-8') as f:
        for pair in eval_pairs:
            f.write(json.dumps(clean_pair(pair), ensure_ascii=False) + '\n')

    print(f"\nOutput written:")
    print(f"  {TRAIN_FILE}  ->  {len(train_pairs)} pairs")
    print(f"  {EVAL_FILE}   ->  {len(eval_pairs)} pairs")

    # Preview 5 samples
    print("\n--- Sample extractions ---")
    for pair in random.sample(train_pairs, min(5, len(train_pairs))):
        print(f"\nSOURCE: {pair.get('_source', 'n/a')}")
        print(f"INST:   {pair['instruction']}")
        print(f"OUT:    {pair['output'][:220]}...")


if __name__ == '__main__':
    main()
