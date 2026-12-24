# Exercises: Databases and SQL

Ten problems, easy to harder. For the first one, write down your answer before running anything. Worked answers are in [solutions.md](solutions.md). Give each problem a real attempt before you open them.

Back to the [topic](../README.md).

## The data

A small project collects speech recordings. Each clip belongs to a speaker (sometimes unknown), may be marked as noisy (1), clean (0) or not checked yet (`NULL`), and can carry several tags. All of it is invented. Save this as `make_clips.py` in an empty folder:

```python
import sqlite3

SCRIPT = """
CREATE TABLE speakers (
    speaker_id INTEGER PRIMARY KEY, name TEXT NOT NULL, accent TEXT NOT NULL) STRICT;
CREATE TABLE clips (
    clip_id     INTEGER PRIMARY KEY,
    speaker_id  INTEGER REFERENCES speakers,
    seconds     REAL NOT NULL CHECK (seconds > 0),
    recorded_on TEXT NOT NULL,
    noisy       INTEGER CHECK (noisy IN (0, 1))) STRICT;
CREATE TABLE tags (tag_id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE) STRICT;
CREATE TABLE clip_tags (
    clip_id INTEGER NOT NULL REFERENCES clips,
    tag_id  INTEGER NOT NULL REFERENCES tags,
    PRIMARY KEY (clip_id, tag_id)) STRICT;

INSERT INTO speakers (name, accent) VALUES
    ('Amal', 'north'), ('Bruno', 'south'), ('Chen', 'north'), ('Dita', 'east'), ('Emre', 'south');
INSERT INTO clips (speaker_id, seconds, recorded_on, noisy) VALUES
    (1, 4.0, '2030-04-28', 0), (1, 6.5, '2030-05-02', NULL), (1, 3.0, '2030-05-10', 1),
    (2, 8.0, '2030-05-03', 0), (2, 2.5, '2030-05-15', 0),    (3, 7.0, '2030-05-04', NULL),
    (3, 5.0, '2030-06-01', 0), (4, 9.5, '2030-05-20', 1),    (NULL, 4.5, '2030-05-21', 0),
    (2, 6.0, '2030-05-30', NULL);
INSERT INTO tags (name) VALUES ('read'), ('spontaneous'), ('question');
INSERT INTO clip_tags VALUES
    (1, 1), (2, 1), (2, 3), (3, 2), (4, 1), (4, 3), (6, 2), (8, 2), (8, 3), (10, 1);
"""


def make_db(path=":memory:"):
    """Return a connection to a fresh copy of the data."""
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCRIPT)
    return con
```

Start each answer with `from make_clips import make_db` and `con = make_db()`, so that every problem sees the original rows.

## Warm up

**1. Count the gaps.** Predict these six numbers, then check them with one query: the number of clips; `COUNT(noisy)`; the number of clips where `noisy = 0`, where `noisy <> 0` and where `noisy IS NULL`; and `SUM(noisy)`.

**2. Longest in May.** List the `clip_id` and `seconds` of the three longest clips recorded in May 2030, longest first.

**3. A table that says no.** Create a table `devices` with a required, unique serial number, a kind that must be `phone` or `headset`, and a positive sample rate that defaults to 16000. Make it `STRICT`. Show that three different bad inserts are refused and one good insert gets the default.

## Core

**4. Regular speakers.** Counting only clips of at least 3 seconds, find the speakers who have two or more. Show the `speaker_id`, the number of clips and the total seconds, largest total first.

**5. Everyone, even the silent.** Show each speaker's name, number of clips and mean clip length, including speakers with no clips. Then explain why `SELECT name FROM speakers WHERE speaker_id NOT IN (SELECT speaker_id FROM clips)` returns nothing, and fix it.

**6. Too many seconds.** A colleague reports the total length of tagged clips with `SELECT SUM(seconds) FROM clips JOIN clip_tags USING (clip_id)`. (`USING (clip_id)` is short for `ON` with equal columns of that name.) Show why the number is wrong and give the right one.

## Harder

**7. Merge two speakers.** Two speaker rows turn out to be one person. Write `merge_speakers(con, old_id, new_id)` that moves the clips of `old_id` to `new_id` and deletes the old row, all or nothing. A missing `old_id` or `new_id` must raise an error and change nothing. Test both cases.

**8. Fix the search.** Find an input that makes this function return every speaker. Then fix it, and write `find_by_name(con, part)` that returns the names containing `part`.

```python
def find_by_accent(con, accent):
    sql = f"SELECT name FROM speakers WHERE accent = '{accent}'"
    return [row[0] for row in con.execute(sql)]
```

**9. A slow lookup.** Make a table `events` with 100,000 rows (`event_id`, `clip_no`, `played_on`), where `clip_no` is a random number from 0 to 999. Write a query that counts the plays of one clip since a given date. Print its plan, add a suitable index, print the plan again and check that the result did not change.

**10. A training table.** For each speaker, as known on `2030-05-15`, produce the number of clips recorded before that date and the length of the most recent one. Keep speakers with none. Then assign two of the five speakers to a test set with a seed, and store the assignment in a table.
