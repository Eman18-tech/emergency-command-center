import re
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

URGENCY_LEVELS = ["Low", "Medium", "High", "Critical"]

# The 36 original categories are grouped into 6 report types.
# If a message belongs to several groups, the FIRST group in this list is used
# (dangerous and rare types come first so that they are not lost).
TYPE_GROUPS = [
    ("fire",                  ["fire"]),
    ("search_and_rescue",     ["search_and_rescue", "missing_people", "death"]),
    ("medical_help",          ["medical_help"]),
    ("infrastructure",        ["electricity", "transport"]),
    ("shelter_and_buildings", ["shelter", "buildings"]),
    ("food_and_water",        ["food", "water"]),
]

BASE_URGENCY = {
    "fire": "Critical",
    "search_and_rescue": "Critical",
    "medical_help": "High",
    "food_and_water": "High",
    "shelter_and_buildings": "Medium",
    "infrastructure": "Low",
}

CRITICAL_WORDS = {"trapped", "dying", "bleeding", "unconscious", "collapsed",
                  "rubble", "burning", "dead"}
HIGH_WORDS = {"urgent", "urgently", "asap", "immediately", "emergency"}


def matched_urgency_words(text):
    """Return rubric escalation words found in text (critical words first)."""
    words = set(re.findall(r"[a-z]+", str(text).lower()))
    critical = sorted(words & CRITICAL_WORDS)
    high = sorted(words & HIGH_WORDS)
    return critical, high


def assign_urgency(text, report_type):
    """Return the urgency of one report using the rubric above."""
    critical, high = matched_urgency_words(text)
    if critical:                                   
        return "Critical"
    urgency = BASE_URGENCY[report_type]
    if high and urgency in ("Low", "Medium"):
        return "High"
    return urgency


def load_dataset(min_per_type=10, include_all_genres=True):
    """Return a DataFrame with the columns: text, type, urgency."""
    messages_file = DATA_DIR / "disaster_messages.csv"
    categories_file = DATA_DIR / "disaster_categories.csv"
    if not messages_file.exists() or not categories_file.exists():
        raise FileNotFoundError(
            "Put disaster_messages.csv and disaster_categories.csv inside the 'data' folder.")

    messages = pd.read_csv(messages_file)
    categories = pd.read_csv(categories_file)
    df = messages.merge(categories, on="id")          # join both files using the id
    df = df.drop_duplicates(subset="id")
    print("Messages in the original dataset:", len(df))

    split = df["categories"].str.split(";", expand=True)
    names = [item.rsplit("-", 1)[0] for item in split.iloc[0]]
    flags = split.apply(lambda col: col.str.rsplit("-", n=1).str[1].astype(int))
    flags.columns = names
    df = pd.concat([df.reset_index(drop=True), flags.reset_index(drop=True)], axis=1)

    if not include_all_genres:
        df = df[df["genre"] == "direct"]
    print("Messages used:", len(df), "(all genres)" if include_all_genres else "(direct only)")

    def pick_type(row):
        for group_name, categories_in_group in TYPE_GROUPS:
            if any(row[category] > 0 for category in categories_in_group):
                return group_name
        return None

    df["type"] = df.apply(pick_type, axis=1)
    df = df.dropna(subset=["type"])                    # keep messages that have a type

    df = df.rename(columns={"message": "text"})
    df = df[["text", "type"]].copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 3]
    df = df.drop_duplicates(subset="text")             # remove repeated messages

    counts = df["type"].value_counts()                 # drop very rare types
    df = df[df["type"].isin(counts[counts >= min_per_type].index)]

    df["urgency"] = [assign_urgency(t, y) for t, y in zip(df["text"], df["type"])]
    df = df.reset_index(drop=True)
    print("Final dataset:", len(df), "reports,", df["type"].nunique(), "types")
    return df
