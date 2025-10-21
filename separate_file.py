# hindi_spell_checker_split_files.py
import os
import re
import difflib
import pandas as pd

from indicnlp import common
from indicnlp.normalize.indic_normalize import IndicNormalizerFactory

# Optional fast edit-distance
try:
    import Levenshtein
    have_lev = True
except Exception:
    have_lev = False

# Add this import near the top, below other imports
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate


# ---------- CONFIG ----------
LEXICON_FILE = "hindi_words.txt"
CORRECT_FILE = "correct_words.txt"
INCORRECT_FILE = "incorrect_words.txt"


# ---------- NORMALIZER ----------
factory = IndicNormalizerFactory()
normalizer = factory.get_normalizer("hi")


def normalize_word(w):
    if not w:
        return w
    w = w.strip()
    try:
        return normalizer.normalize(w)
    except Exception:
        return w


def clean_word(w):
    if not isinstance(w, str):
        return ""
    w = re.sub(r"[^\u0900-\u097F]", "", w)  # keep only Devanagari
    return w.strip()


# ---------- BUILD LEXICON ----------
def build_lexicon():
    words = set()
    if os.path.exists(LEXICON_FILE):
        with open(LEXICON_FILE, encoding="utf-8") as f:
            for line in f:
                w = line.strip()
                if w:
                    words.add(normalize_word(w))
        print(f"Loaded {len(words)} words from {LEXICON_FILE}")
    else:
        print(f"⚠️ Warning: {LEXICON_FILE} not found.")
    return words


# ---------- LOAD ENGLISH WORDS ----------
import nltk
from nltk.corpus import words as nltk_words
nltk.download("words", quiet=True)
english_lexicon = set(map(str.lower, nltk_words.words()))
print(f"Loaded {len(english_lexicon)} English words for transliteration check.")


def is_transliterated_english_word(word, english_lexicon):
    """
    Convert Devanagari word to Roman using indic_transliteration
    and check if transliterated form exists in English lexicon.
    """
    try:
        roman = transliterate(word, sanscript.DEVANAGARI, sanscript.ITRANS).lower()
        roman = re.sub(r"[^a-z]", "", roman)  # keep only English chars
        if roman in english_lexicon:
            return True
    except Exception:
        return False
    return False


# ---------- SPELL CHECK ----------
def suggest_candidates(word, wordlist, n=5, cutoff=0.6):
    if have_lev:
        scored = []
        for w in wordlist:
            try:
                r = Levenshtein.ratio(word, w)
                if r >= cutoff:
                    scored.append((r, w))
            except Exception:
                pass
        scored.sort(reverse=True)
        return [w for _, w in scored[:n]]
    else:
        return difflib.get_close_matches(word, wordlist, n=n, cutoff=cutoff)


def check_spelling(word_list, lexicon_set):
    lex_sorted = sorted(lexicon_set)
    correct_words = []
    incorrect_words = []

    for raw in word_list:
        w = raw.strip()
        if not w:
            continue
        nw = normalize_word(clean_word(w))

        # 1️⃣ Hindi Lexicon Check
        if nw in lexicon_set:
            correct_words.append(w)
            continue

        # 2️⃣ 🔹 NEW Transliteration-based English Word Check
        if is_transliterated_english_word(nw, english_lexicon):
            correct_words.append(w)
            continue

        # 3️⃣ Generate Suggestions (for actual incorrect words)
        sugg = suggest_candidates(nw, lex_sorted, n=5, cutoff=0.55)

        # Matra-based stem check
        matra_pattern = re.compile("[\u093E-\u094C\u0962\u0963\u094D\u093C\u0902\u0901]+")
        stem = matra_pattern.sub("", nw)
        if stem and stem in lexicon_set:
            sugg.insert(0, stem)  # prioritize stem if exists

        # Store word with suggestions (comma-separated)
        incorrect_words.append((w, ", ".join(sugg)))

    return correct_words, incorrect_words


# ---------- MAIN EXECUTION ----------
if __name__ == "__main__":
    df = pd.read_csv("Unique Words Data.csv")
    my_words = [w.strip() for w in df["word"][:5000].to_list()]

    print("Building lexicon...")
    lex = build_lexicon()
    lex = set(normalize_word(x) for x in lex if x and x.strip())

    print("Running spell check...")
    correct_words, incorrect_words = check_spelling(my_words, lex)

    # Save correct words
    with open(CORRECT_FILE, "w", encoding="utf-8") as f:
        for w in correct_words:
            f.write(w + "\n")

    # Save incorrect words with suggestions
    with open(INCORRECT_FILE, "w", encoding="utf-8") as f:
        for w, sugg in incorrect_words:
            line = w
            if sugg:
                line += " | Suggestions: " + sugg
            f.write(line + "\n")

    print(f"Correct words saved to '{CORRECT_FILE}' ({len(correct_words)} entries)")
    print(f"Incorrect words saved to '{INCORRECT_FILE}' ({len(incorrect_words)} entries)")
