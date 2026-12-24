# Solutions: Databases and SQL

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Other correct solutions exist. Run these with `make_clips.py` in the same folder. Outputs come from SQLite 3.53.4.

## 1. Count the gaps

The noisy column holds five zeros, two ones and three `NULL`s. `COUNT(noisy)` skips the `NULL`s, and neither `noisy = 0` nor `noisy <> 0` is true for them, so 5 and 2 add up to 7, three short of the 10 clips. A comparison is 1 or 0 when known, so summing it counts the true rows.

```python
from make_clips import make_db

con = make_db()
print(con.execute("""
    SELECT COUNT(*), COUNT(noisy), SUM(noisy = 0), SUM(noisy <> 0),
           SUM(noisy IS NULL), SUM(noisy)
    FROM clips
""").fetchone())
```

```text
(10, 7, 5, 2, 3, 2)
```

## 2. Longest in May

Text dates in the `YYYY-MM-DD` form compare in calendar order. The second sort column fixes the order of equal lengths.

```python
con = make_db()
for row in con.execute("""
    SELECT clip_id, seconds FROM clips
    WHERE recorded_on BETWEEN '2030-05-01' AND '2030-05-31'
    ORDER BY seconds DESC, clip_id
    LIMIT 3
"""):
    print(row)
```

```text
(8, 9.5)
(4, 8.0)
(6, 7.0)
```

## 3. A table that says no

`NOT NULL` is separate from the other rules: a `CHECK` alone would let a `NULL` kind through.

```python
import sqlite3

con = make_db()
con.execute("""
    CREATE TABLE devices (
        device_id   INTEGER PRIMARY KEY,
        serial      TEXT NOT NULL UNIQUE,
        kind        TEXT NOT NULL CHECK (kind IN ('phone', 'headset')),
        sample_rate INTEGER NOT NULL DEFAULT 16000 CHECK (sample_rate > 0)
    ) STRICT
""")
add = "INSERT INTO devices (serial, kind) VALUES (?, ?)"
con.execute(add, ("A-1", "phone"))
for bad in [("A-1", "headset"), ("A-2", "laptop"), (None, "phone")]:
    try:
        con.execute(add, bad)
    except sqlite3.IntegrityError as error:
        print(error)
print(con.execute("SELECT * FROM devices").fetchall())
```

```text
UNIQUE constraint failed: devices.serial
CHECK constraint failed: kind IN ('phone', 'headset')
NOT NULL constraint failed: devices.serial
[(1, 'A-1', 'phone', 16000)]
```

## 4. Regular speakers

The length rule is about single clips, so it goes in `WHERE`. The count is about a group, so it goes in `HAVING`. `IS NOT NULL` leaves out the clip of unknown speaker.

```python
con = make_db()
for row in con.execute("""
    SELECT speaker_id, COUNT(*) AS clips, SUM(seconds) AS total
    FROM clips
    WHERE seconds >= 3 AND speaker_id IS NOT NULL
    GROUP BY speaker_id
    HAVING COUNT(*) >= 2
    ORDER BY total DESC, speaker_id
"""):
    print(row)
```

```text
(2, 2, 14.0)
(1, 3, 13.5)
(3, 2, 12.0)
```

## 5. Everyone, even the silent

`LEFT JOIN` keeps Emre. `COUNT(c.clip_id)` gives him 0, and the mean of no values is `NULL` (`None` in Python). The `NOT IN` query fails because clip 9 has a `NULL` speaker: Emre's test includes "5 differs from `NULL`", which is unknown.

```python
con = make_db()
for row in con.execute("""
    SELECT s.name, COUNT(c.clip_id), ROUND(AVG(c.seconds), 2)
    FROM speakers AS s LEFT JOIN clips AS c ON c.speaker_id = s.speaker_id
    GROUP BY s.speaker_id
    ORDER BY s.speaker_id
"""):
    print(row)

silent = """
    SELECT name FROM speakers AS s
    WHERE NOT EXISTS (SELECT 1 FROM clips AS c WHERE c.speaker_id = s.speaker_id)
"""
print(con.execute(silent).fetchall())
```

```text
('Amal', 3, 4.5)
('Bruno', 3, 5.5)
('Chen', 2, 6.0)
('Dita', 1, 9.5)
('Emre', 0, None)
[('Emre',)]
```

`NOT EXISTS` asks whether any matching row exists, so a `NULL` elsewhere does no harm. Adding `WHERE speaker_id IS NOT NULL` to the subquery works too.

## 6. Too many seconds

The join has one row per clip **and tag**, so a clip with two tags is added twice. Filter with `IN` instead of joining.

```python
con = make_db()
wrong = "SELECT COUNT(*), SUM(seconds) FROM clips JOIN clip_tags USING (clip_id)"
right = """
    SELECT COUNT(*), SUM(seconds) FROM clips
    WHERE clip_id IN (SELECT clip_id FROM clip_tags)
"""
print(con.execute(wrong).fetchone())
print(con.execute(right).fetchone())
```

```text
(10, 68.0)
(7, 44.0)
```

## 7. Merge two speakers

Both statements sit in one `with con:` block, so an exception anywhere undoes both. The foreign key refuses a `new_id` that does not exist. A missing `old_id` is not an error for SQL (the statements just change nothing), so check `rowcount` and raise inside the block.

```python
import sqlite3

def merge_speakers(con, old_id, new_id):
    if old_id == new_id:
        raise ValueError("old_id and new_id must differ")
    with con:
        con.execute("UPDATE clips SET speaker_id = ? WHERE speaker_id = ?", (new_id, old_id))
        deleted = con.execute("DELETE FROM speakers WHERE speaker_id = ?", (old_id,))
        if deleted.rowcount != 1:
            raise ValueError(f"no speaker {old_id}")

con = make_db()
count = "SELECT speaker_id, COUNT(*) FROM clips GROUP BY speaker_id"
for old_id, new_id in [(2, 99), (42, 1), (2, 1)]:
    try:
        merge_speakers(con, old_id, new_id)
        print("merged", old_id, "into", new_id)
    except (ValueError, sqlite3.IntegrityError) as error:
        print("refused:", error)
    print(con.execute(count).fetchall())
```

```text
refused: FOREIGN KEY constraint failed
[(None, 1), (1, 3), (2, 3), (3, 2), (4, 1)]
refused: no speaker 42
[(None, 1), (1, 3), (2, 3), (3, 2), (4, 1)]
merged 2 into 1
[(None, 1), (1, 6), (3, 2), (4, 1)]
```

The row with `None` is the clip of unknown speaker. It comes first because SQLite sorts `NULL` first, and `GROUP BY` happens to return groups in sorted order here. Add `ORDER BY` when the order matters.

## 8. Fix the search

A quote in the input ends the text early, and the rest is read as SQL. Placeholders keep the input as a value. For `find_by_name`, the `%` signs are added to the value in Python.

```python
def find_by_accent(con, accent):
    sql = f"SELECT name FROM speakers WHERE accent = '{accent}'"
    return [row[0] for row in con.execute(sql)]

con = make_db()
print(find_by_accent(con, "x' OR '1'='1"))

def find_by_accent(con, accent):
    sql = "SELECT name FROM speakers WHERE accent = ? ORDER BY speaker_id"
    return [row[0] for row in con.execute(sql, (accent,))]

def find_by_name(con, part):
    sql = "SELECT name FROM speakers WHERE name LIKE ? ORDER BY speaker_id"
    return [row[0] for row in con.execute(sql, (f"%{part}%",))]

print(find_by_accent(con, "x' OR '1'='1"))
print(find_by_accent(con, "north"))
print(find_by_name(con, "m"))
print(find_by_name(con, "%"))
```

```text
['Amal', 'Bruno', 'Chen', 'Dita', 'Emre']
[]
['Amal', 'Chen']
['Amal', 'Emre']
['Amal', 'Bruno', 'Chen', 'Dita', 'Emre']
```

The last call shows that a `%` typed by the user is still a wildcard. The input is still treated as a value, so it cannot change the query, but the matches may surprise the user. If that matters, escape `%` and `_` and add an `ESCAPE` clause, or use `WHERE instr(name, ?) > 0` for a plain "contains" test (which is case sensitive).

## 9. A slow lookup

The query has an equality on `clip_no` and a range on `played_on`, so the index lists `clip_no` first and `played_on` second. With both columns in the index, SQLite can count without reading the table, which it reports as a **covering** index.

```python
import random
import sqlite3

con = sqlite3.connect(":memory:")
con.execute("CREATE TABLE events (event_id INTEGER PRIMARY KEY, clip_no INTEGER, played_on TEXT)")
rng = random.Random(0)
con.executemany("INSERT INTO events (clip_no, played_on) VALUES (?, ?)",
                ((rng.randrange(1000), f"2030-{rng.randint(1, 12):02d}-15")
                 for _ in range(100_000)))

query = "SELECT COUNT(*) FROM events WHERE clip_no = ? AND played_on >= ?"
args = (7, "2030-07-01")

def plan():
    return con.execute("EXPLAIN QUERY PLAN " + query, args).fetchone()[-1]

before = con.execute(query, args).fetchone()
print(plan())
con.execute("CREATE INDEX idx_events_clip_day ON events (clip_no, played_on)")
print(plan())
print(before == con.execute(query, args).fetchone())
```

```text
SCAN events
SEARCH events USING COVERING INDEX idx_events_clip_day (clip_no=? AND played_on>?)
True
```

## 10. A training table

The date condition is inside the first query, before anything is counted or ranked, so clips from 15 May onwards cannot slip in. `LEFT JOIN` from `speakers` keeps those with no earlier clip.

```python
import random

con = make_db()
features = """
    WITH earlier AS (
        SELECT speaker_id, seconds,
               COUNT(*) OVER (PARTITION BY speaker_id) AS clips,
               ROW_NUMBER() OVER (PARTITION BY speaker_id
                                  ORDER BY recorded_on DESC, clip_id DESC) AS newest
        FROM clips WHERE recorded_on < :cutoff
    )
    SELECT s.speaker_id, COALESCE(e.clips, 0), e.seconds
    FROM speakers AS s
    LEFT JOIN earlier AS e ON e.speaker_id = s.speaker_id AND e.newest = 1
    ORDER BY s.speaker_id
"""
for row in con.execute(features, {"cutoff": "2030-05-15"}):
    print(row)

ids = [r[0] for r in con.execute("SELECT speaker_id FROM speakers ORDER BY speaker_id")]
random.Random(1).shuffle(ids)
with con:
    con.execute("CREATE TABLE split (speaker_id INTEGER PRIMARY KEY REFERENCES speakers, "
                "part TEXT NOT NULL) STRICT")
    con.executemany("INSERT INTO split VALUES (?, ?)",
                    [(s, "test" if i < 2 else "train") for i, s in enumerate(ids)])
print(con.execute("SELECT * FROM split ORDER BY speaker_id").fetchall())
```

```text
(1, 3, 3.0)
(2, 1, 8.0)
(3, 1, 7.0)
(4, 0, None)
(5, 0, None)
[(1, 'train'), (2, 'train'), (3, 'test'), (4, 'test'), (5, 'train')]
```

Speaker 2's clip of 15 May is excluded, since the cut-off is "before". The split is by speaker, so no voice appears in both parts. Storing it means that adding speakers later does not move old ones around.
