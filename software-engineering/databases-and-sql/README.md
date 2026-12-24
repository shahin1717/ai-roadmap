# Databases and SQL

**Course:** [Software Engineering](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

After a few weeks of experiments you have a folder of files with names like `results_v2_final.csv`, and finding your best run means opening them one by one. A database keeps the data in one place, refuses values that break your rules and answers that question in a few lines. You will use SQLite, which ships with Python, and finish with a small experiment tracker.

## Learning goals

By the end of this topic you can:

- design tables with keys and constraints that refuse bad data;
- filter, summarise and join tables, and predict what missing values and repeated rows do to a result;
- change data inside transactions and pass values from Python without allowing SQL injection;
- speed up a query with an index, and build a training table that uses only what was known in time.

## Prerequisites

- [Python Basics](../../getting-started/python-basics/README.md), especially [containers](../../getting-started/python-basics/README.md#3-lists-tuples-and-dictionaries) and [functions](../../getting-started/python-basics/README.md#5-functions), plus [files](../python-beyond-the-basics/README.md#6-files-csv-and-json) and [exceptions](../python-beyond-the-basics/README.md#7-exceptions). You need Python 3.10 or newer with SQLite 3.37 or newer. Check with `import sqlite3; print(sqlite3.sqlite_version)`.

## Outline

[Why a database](#1-why-a-database), [tables](#2-tables-types-and-constraints), [queries](#3-asking-questions), [summaries](#4-summarising), [several tables](#5-several-tables), [safe changes](#6-changing-data-safely), [SQL from Python](#7-sql-from-python), [indexes](#8-making-queries-fast), [further tools](#9-going-further), then a [mini-project](#mini-project-an-experiment-tracker).

> [!NOTE]
> **Concept ownership.** This topic teaches relational tables, SQL, keys, joins, transactions, indexes, normalization and SQL injection in full. Later topics recap them and link back (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Serving data over HTTP | [APIs and Web Services](../apis-and-web-services/README.md) |
| Running a database server in a container | [Docker, Deployment and CI/CD](../docker-deployment-and-ci-cd/README.md) |
| Cleaning data in depth | [Data Cleaning](../../machine-learning/data-cleaning/README.md) |
| Many threads sharing a connection | [Concurrency in Python](../concurrency-in-python/README.md) |

## Key intuition

| Word | Meaning |
|---|---|
| table, row, column | a named grid about one kind of thing: one item per row, one property per column |
| key | a column (or columns) that identifies a row |
| transaction | a group of changes that happen together or not at all |
| index | a sorted lookup structure that saves reading the whole table |

The running example is a wildlife project: cameras in the field take photos, and volunteers note the animals in them. Blocks on this page share one Python session and create a file `traps.db`, so run them in order in an empty practice folder.

### 1. Why a database

A CSV file is fine until several programs write to it at once, or two files must agree with each other, or someone types `tall` into a number column. A **database** is an organised store managed by software that enforces rules, records relationships and fetches only the rows you ask for, so you need not load everything into memory. In a **relational database** the data live in **tables**. Each **row** is one item, each **column** one property, and tables can refer to each other. You talk to it in **SQL** (Structured Query Language): you state what you want and the database works out how to get it.

```python
import sqlite3
print(sqlite3.sqlite_version)    # the version of the database engine
```

```text
3.53.4
```

**SQLite** is a database engine that runs inside your program and keeps a whole database in one ordinary file. Python's [`sqlite3`](https://docs.python.org/3/library/sqlite3.html) module drives it, so there is nothing to install. Server databases such as PostgreSQL run as a separate program that many machines reach over a network, with user accounts and far better handling of many writers. Most SQL here works in both, and this page points out the main differences. The outputs on this page come from that version.

A file is still the better choice for a fixed dataset that you read from start to end or hand to someone else. **CSV** opens anywhere. **Parquet** is a binary format that stores a table column by column with its types, which suits large analytic tables (from Python you need a library such as `pyarrow`).

**Check yourself:** (1) You train once on 10,000 labelled sentences that never change. Database or file? (2) In a table of photos, what is a row and what is a column?

<details><summary>Answers</summary>

(1) A file. Nothing changes, nothing is related and every row is read. (2) A row is one photo. A column is one property of every photo, such as its size.

</details>

### 2. Tables, types and constraints

`CREATE TABLE` lists the columns, each with a type and any **constraints**, which are rules checked on every write. `PRIMARY KEY` identifies the row, `NOT NULL` requires a value (`NULL` means "no value"), `UNIQUE` forbids repeats, `CHECK` states a condition that must not be false, and `DEFAULT` fills in a value that an insert leaves out.

SQLite's basic types are `INTEGER`, `REAL` (decimal numbers), `TEXT` and `BLOB` (raw bytes). It has no date type, so store dates as `'YYYY-MM-DD'` text, which sorts correctly. By default a column type is only a preference: an `INTEGER` column accepts the text `'lots'`, which PostgreSQL would reject. Ending the table with `STRICT` (version 3.37 or newer) makes SQLite reject it too.

`connect` opens the database file, creating it if needed, and `executescript` runs several statements. An `INTEGER PRIMARY KEY` left out of an insert gets a number automatically.

```python
from pathlib import Path
Path("traps.db").unlink(missing_ok=True)   # start fresh each time
con = sqlite3.connect("traps.db")
con.execute("PRAGMA foreign_keys = ON")    # see section 5
con.executescript("""
CREATE TABLE cameras (
    camera_id INTEGER PRIMARY KEY,
    code      TEXT NOT NULL UNIQUE,
    habitat   TEXT NOT NULL CHECK (habitat IN ('forest', 'marsh', 'meadow')),
    batteries INTEGER NOT NULL DEFAULT 4 CHECK (batteries >= 0)
) STRICT;
CREATE TABLE photos (
    photo_id  INTEGER PRIMARY KEY,
    camera_id INTEGER REFERENCES cameras (camera_id),
    taken_on  TEXT NOT NULL,
    size_mb   REAL NOT NULL CHECK (size_mb > 0),
    quality   INTEGER CHECK (quality BETWEEN 1 AND 5)
) STRICT;
""")
con.execute("""INSERT INTO cameras (code, habitat) VALUES
    ('north', 'forest'), ('pond', 'marsh'), ('hill', 'meadow'), ('creek', 'forest')""")
con.execute("""INSERT INTO photos (camera_id, taken_on, size_mb, quality) VALUES
    (1, '2030-05-01', 2.1, 4), (1, '2030-05-03', 1.9, NULL), (1, '2030-05-09', 2.4, 5),
    (2, '2030-05-02', 3.4, 2), (2, '2030-05-08', 3.0, NULL), (3, '2030-05-04', 2.6, 3),
    (NULL, '2030-05-06', 2.2, 4)""")
con.commit()                               # save the inserts
```

With `sqlite3`'s default settings an `INSERT` opens a transaction, which `commit` saves. The last photo came from a memory card with no camera noted.

The block below adds a helper that prints query results as text tables (Python's `None` is SQL's `NULL`), then tries three writes that break rules (the last names a camera that does not exist). When you finish with a connection, call `con.close()`, and commit first, because closing does not save pending changes.

```python
def show(con, sql, params=()):    # print a query result as a text table
    cursor = con.execute(sql, params)
    names = [column[0] for column in cursor.description]
    rows = [["NULL" if v is None else str(v) for v in row] for row in cursor]
    widths = [max(map(len, cells)) for cells in zip(names, *rows)]
    for line in [names, *(rows or [["(no rows)"]])]:
        print("  ".join(cell.ljust(w) for cell, w in zip(line, widths)).rstrip())

for sql in ["INSERT INTO cameras (code, habitat) VALUES ('north', 'marsh')",
            "INSERT INTO photos (taken_on, size_mb) VALUES ('2030-05-07', 'huge')",
            "INSERT INTO photos (camera_id, taken_on, size_mb) VALUES (99, '2030-05-07', 1.0)"]:
    try:
        con.execute(sql)
    except sqlite3.IntegrityError as error:
        print(error)
con.rollback()                             # end the transaction they opened
```

```text
UNIQUE constraint failed: cameras.code
cannot store TEXT value in REAL column photos.size_mb
FOREIGN KEY constraint failed
```

**Check yourself:** (1) Does `CHECK (quality BETWEEN 1 AND 5)` reject a `NULL` quality? (2) In a table without `STRICT`, why add `NOT NULL` to a `TEXT PRIMARY KEY`?

<details><summary>Answers</summary>

(1) No. The condition is unknown, which is not false. Add `NOT NULL` to require a value. (2) Otherwise SQLite, unlike the SQL standard, lets that key be `NULL`.

</details>

### 3. Asking questions

`SELECT` names the columns (`*` means all), `FROM` the table, `WHERE` keeps the rows that pass a condition, `ORDER BY` sorts (`DESC` for descending) and `LIMIT` caps the count. Text goes in single quotes, and equality is a single `=`. `IN` matches any value in a list, `BETWEEN` includes both ends and `SELECT DISTINCT` removes repeated rows from the result.

```python
show(con, """SELECT photo_id, taken_on, size_mb FROM photos
    WHERE taken_on BETWEEN '2030-05-01' AND '2030-05-06' AND camera_id IN (1, 2)
    ORDER BY size_mb DESC, photo_id LIMIT 2""")
```

```text
photo_id  taken_on    size_mb
4         2030-05-02  3.4
1         2030-05-01  2.1
```

`LIKE` matches text against a pattern, as in `code LIKE '%O%'`: `%` stands for any run of characters and `_` for exactly one. SQLite's `LIKE` ignores the case of ASCII letters; PostgreSQL's does not (it has `ILIKE` for that). A table has **no inherent order**: without `ORDER BY`, rows may come back in any order. SQLite sorts `NULL` first in ascending order and PostgreSQL sorts it last.

#### NULL and three-valued logic

`NULL` means unknown or missing. Comparing anything with it gives neither true nor false but **unknown**, even `NULL = NULL`, and `WHERE` keeps only rows where the condition is true.

```python
show(con, """SELECT photo_id, quality, quality = NULL AS equals_null,
    quality IS NULL AS is_null FROM photos WHERE photo_id <= 3""")
show(con, "SELECT code FROM cameras WHERE camera_id NOT IN (SELECT camera_id FROM photos)")
```

```text
photo_id  quality  equals_null  is_null
1         4        NULL         0
2         NULL     NULL         1
3         5        NULL         0
code
(no rows)
```

In the first table 1 is true, 0 is false and `NULL` is unknown. So `WHERE quality = NULL` finds nothing; write `IS NULL` or `IS NOT NULL`. Both `quality < 4` and `quality >= 4` leave unrated photos out.

The second query looks for cameras with no photos, using a query in brackets (a **subquery**) as the list for `NOT IN`. `creek` has no photos, yet the query returns nothing. Its test for `creek` is "4 differs from 1, from 2, from 3 and from `NULL`". The last comparison is unknown, so the whole condition is never true. Adding `WHERE camera_id IS NOT NULL` inside the brackets gives `creek`.

**Check yourself:** (1) Does `WHERE quality <> 5` return unrated photos? (2) What does `'img7' LIKE 'IMG_'` give in SQLite?

<details><summary>Answers</summary>

(1) No. `NULL <> 5` is unknown. Add `OR quality IS NULL`. (2) 1: letter case is ignored and `_` matches the `7`.

</details>

### 4. Summarising

An **aggregate function** turns many rows into one value: `COUNT`, `SUM`, `AVG`, `MIN`, `MAX`. `COUNT(*)` counts rows, while `COUNT(quality)` counts rows where `quality` is not `NULL`. The others skip `NULL` too. `AS` names a result column, `GROUP BY` makes one output row per distinct value and `HAVING` filters those groups.

```python
show(con, "SELECT COUNT(*) AS photos, COUNT(quality) AS rated, AVG(quality) AS mean FROM photos")
show(con, """SELECT camera_id, COUNT(*) AS photos, ROUND(SUM(size_mb), 1) AS total_mb
    FROM photos WHERE taken_on >= '2030-05-02'
    GROUP BY camera_id HAVING COUNT(*) >= 2 ORDER BY total_mb DESC""")
```

```text
photos  rated  mean
7       5      3.6
camera_id  photos  total_mb
2          2       6.4
1          2       4.3
```

The logical order of evaluation differs from the order you write: `FROM` (with its joins), `WHERE` (drop rows), `GROUP BY`, `HAVING` (drop groups), `SELECT` and `DISTINCT`, then `ORDER BY` and `LIMIT`. The engine may take shortcuts, but the result is as if it ran this way. That is why `WHERE COUNT(*) >= 2` is an error: when `WHERE` runs there are no groups yet.

In a grouped query, select only grouped columns and aggregates. SQLite also accepts other columns and fills them from some row of the group, where PostgreSQL raises an error.

**Check yourself:** (1) When is `COUNT(*)` larger than `COUNT(quality)`? (2) Where do you put "taken in May", and where "more than 100 photos"?

<details><summary>Answers</summary>

(1) When some counted row has a `NULL` quality. (2) The date in `WHERE`, since it is about single rows. The count in `HAVING`, since it is about a group.

</details>

### 5. Several tables

Suppose every photo row also stored its camera's habitat, so `north` appeared as "forest" on three rows. If it turns out to stand in a meadow and you fix only two, the database says two different things about one camera. This is an **update anomaly**. **Normalization** means arranging tables so that each fact is stored once, in the table about the thing it describes: habitat belongs in `cameras`.

A **primary key** identifies a row. A **foreign key** is a column holding the key of a row in another table, as `photos.camera_id` does. One camera has many photos, a **one-to-many** relationship. One photo can show several species and one species appears in many photos, which is **many-to-many** and needs a third table with a row per pair. Below, `sightings` is that table.

```mermaid
erDiagram
    CAMERAS ||--o{ PHOTOS : takes
    PHOTOS ||--o{ SIGHTINGS : contains
    SPECIES ||--o{ SIGHTINGS : "appears in"
```

```python
con.executescript("""
CREATE TABLE species (species_id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE) STRICT;
CREATE TABLE sightings (
    photo_id   INTEGER NOT NULL REFERENCES photos (photo_id),
    species_id INTEGER NOT NULL REFERENCES species (species_id),
    animals    INTEGER NOT NULL CHECK (animals > 0),
    PRIMARY KEY (photo_id, species_id)
) STRICT;
INSERT INTO species (name) VALUES ('deer'), ('fox'), ('heron'), ('otter');
INSERT INTO sightings VALUES (1,1,2), (2,2,1), (3,1,1), (3,2,1), (4,3,1),
                             (5,3,2), (6,1,3), (7,2,1);
""")
```

> [!WARNING]
> SQLite does **not** check foreign keys unless you run `PRAGMA foreign_keys = ON` on each new connection (a `PRAGMA` is a SQLite-specific settings command). Without it, the photo from camera 99 in section 2 would have been accepted. PostgreSQL always checks them.

#### Joins

A **join** combines rows from two tables that satisfy the condition after `ON`. `JOIN` (also written `INNER JOIN`) keeps only matching pairs. `LEFT JOIN` keeps every row of the left table and fills the right side with `NULL` when nothing matches.

```python
per_camera = """SELECT c.code, COUNT(p.photo_id) AS photos
    FROM cameras AS c {} photos AS p ON p.camera_id = c.camera_id
    GROUP BY c.camera_id ORDER BY c.camera_id"""
show(con, per_camera.format("JOIN"))
show(con, per_camera.format("LEFT JOIN"))
show(con, "SELECT ROUND(SUM(size_mb), 1) AS true_mb, COUNT(*) AS rows FROM photos")
show(con, """SELECT ROUND(SUM(p.size_mb), 1) AS joined_mb, COUNT(*) AS rows
    FROM photos AS p JOIN sightings AS s ON s.photo_id = p.photo_id""")
```

```text
code   photos
north  3
pond   2
hill   1
code   photos
north  3
pond   2
hill   1
creek  0
true_mb  rows
17.6     7
joined_mb  rows
20.0       8
```

`c` and `p` are short **aliases**. `creek` appears only with the left join. Count a column from the right table: `COUNT(*)` would report 1 for `creek`, because its row of `NULL`s is still a row. (`format` inserts our own fixed keyword here; never do that with a user's text, as section 7 explains.)

A join produces one row per **matching pair**. Photo 3 shows two species, so in the last query it appears twice and its size is added twice. Nothing warns you about the extra 2.4 MB, so compare row counts after a join. To total a column of one table while filtering on another, use `WHERE photo_id IN (SELECT photo_id FROM sightings)`. To combine totals from two "many" tables, summarise each in its own subquery and then join the summaries.

**Check yourself:** (1) How do you list species never sighted? (2) A photo has 3 sightings and 2 comments. How many rows does joining both produce?

<details><summary>Answers</summary>

(1) `species LEFT JOIN sightings` with `WHERE sightings.photo_id IS NULL`. It finds `otter`. (2) 6, every sighting paired with every comment.

</details>

### 6. Changing data safely

`UPDATE ... SET ... WHERE` changes rows and `DELETE FROM ... WHERE` removes them. **Without `WHERE`, both act on every row.** Run a `SELECT` with the same condition first, then check `rowcount`, the number of rows changed. To insert a row, or update it when its key already exists, there is **UPSERT** (SQLite 3.24 or newer), written `INSERT ... ON CONFLICT (key) DO UPDATE SET ...`.

```python
show(con, "SELECT photo_id FROM photos WHERE camera_id = 1 AND quality IS NULL")
fix = "UPDATE photos SET quality = 3 WHERE camera_id = 1 AND quality IS NULL"
print("updated:", con.execute(fix).rowcount)
con.commit()

print("deleted:", con.execute("DELETE FROM sightings").rowcount)   # forgot WHERE
con.rollback()

add = "UPDATE cameras SET batteries = batteries + ? WHERE code = ?"
try:
    with con:                       # commit at the end, roll back on an error
        con.execute(add, (6, "pond"))
        con.execute(add, (-6, "hill"))
except sqlite3.IntegrityError as error:
    print("refused:", error)
show(con, "SELECT code, batteries FROM cameras WHERE code IN ('hill', 'pond')")
```

```text
photo_id
2
updated: 1
deleted: 8
refused: CHECK constraint failed: batteries >= 0
code  batteries
hill  4
pond  4
```

`rollback` brought all eight sightings back, because the `DELETE` had not been committed. A **transaction** is such a group of changes, and its guarantees are called **ACID**. It is atomic (all changes happen or none do), consistent (it cannot leave declared rules broken), isolated (other connections do not see it half done) and durable (once committed, it survives a crash or power cut).

A connection used in a `with` block commits if the block succeeds and rolls back if it raises. It **does not close** the connection. Moving batteries takes two statements that must both succeed (the `?` marks are filled from the tuple, as section 7 explains). The pond camera had already gained 6 when the second statement failed, and the rollback removed them.

SQLite allows many readers but only **one writer at a time** per database file. A second writer waits (5 seconds by default in `sqlite3`) and then gets `database is locked`, so keep transactions short. PostgreSQL lets many connections write at once and makes them wait when they touch the same rows or keys.

**Check yourself:** (1) A script inserts rows and ends without `commit`. Are they saved? (2) What does `with con:` not do that `with open(...)` does for a file?

<details><summary>Answers</summary>

(1) No, not with the default settings: the open transaction is discarded. (2) It does not close anything.

</details>

### 7. SQL from Python

Pass values separately from the SQL text with **placeholders**: `?` with a tuple, or `:name` with a dictionary. Never build a query from values with f-strings or `+`. A value containing quotes can then change what the query means, which is called **SQL injection**. Here is a harmless demonstration on an invented table in memory:

```python
diary = sqlite3.connect(":memory:")
diary.execute("CREATE TABLE notes (owner TEXT, note TEXT)")
diary.executemany("INSERT INTO notes VALUES (?, ?)", [
    ("ada", "nest box 3 is occupied"), ("ben", "spare key is under the blue pot")])

def notes_unsafe(owner):
    sql = f"SELECT note FROM notes WHERE owner = '{owner}'"    # never do this
    return diary.execute(sql).fetchall()

def notes_safe(owner):
    return diary.execute("SELECT note FROM notes WHERE owner = ?", (owner,)).fetchall()

typed = "nobody' OR '1'='1"
print(notes_unsafe(typed))
print(notes_safe(typed))
diary.row_factory = sqlite3.Row
for row in diary.execute("SELECT * FROM notes WHERE owner = :who", {"who": "ben"}):
    print(row["owner"], "->", row["note"])
```

```text
[('nest box 3 is occupied',), ('spare key is under the blue pot',)]
[]
ben -> spare key is under the blue pot
```

The unsafe query became `WHERE owner = 'nobody' OR '1'='1'`, which is true for every row. With a placeholder the whole string is only a name that nobody has. An honest name such as `O'Brien` also breaks the unsafe version. `executemany`, used above, runs one statement for each item of a list. Placeholders stand for values only, so if a table or column name must vary, check it against a fixed list in your code. The last loop reads one row at a time from the cursor, and `row_factory = sqlite3.Row` lets it use column names.

**Check yourself:** (1) Why `(owner,)` and not `(owner)`? (2) How do you search for names containing the user's `text` with `LIKE`?

<details><summary>Answers</summary>

(1) The comma makes a tuple. `(owner)` is just the string. (2) `WHERE name LIKE ?` with the parameter `f"%{text}%"`. The f-string builds a value, not SQL. A `%` or `_` typed by the user still acts as a wildcard.

</details>

### 8. Making queries fast

To answer `WHERE camera_id = 17`, a database with no help reads every row (a **scan**). An **index** is a sorted copy of one or more columns with a pointer back to each row, so matching entries are found directly, much as with the index of a book. `EXPLAIN QUERY PLAN` says which SQLite will do.

```python
import random
big = sqlite3.connect(":memory:")
big.execute("CREATE TABLE photos (photo_id INTEGER PRIMARY KEY, camera_id INTEGER, size_mb REAL)")
rng = random.Random(0)
big.executemany("INSERT INTO photos (camera_id, size_mb) VALUES (?, ?)",
                ((rng.randrange(500), rng.uniform(1, 5)) for _ in range(200_000)))
explain = "EXPLAIN QUERY PLAN SELECT AVG(size_mb) FROM photos WHERE camera_id = 17"
print(big.execute(explain).fetchone()[-1])
big.execute("CREATE INDEX idx_photos_camera ON photos (camera_id)")
print(big.execute(explain).fetchone()[-1])
```

```text
SCAN photos
SEARCH photos USING INDEX idx_photos_camera (camera_id=?)
```

`SCAN` became `SEARCH ... USING INDEX`. On the machine used for this page the query went from several milliseconds to well under one; the notebook times it on yours. The wording of plans can change between SQLite versions.

An index takes disk space and must be updated on inserts, deletes and changes to its columns, and it helps little when a query needs most of the table. Primary keys and `UNIQUE` columns are already indexed. Foreign key columns are **not**, in SQLite or PostgreSQL, so index the ones you join or filter on.

**Check yourself:** (1) Would an index on `camera_id` help `WHERE size_mb > 4`? (2) Why not index every column?

<details><summary>Answers</summary>

(1) No. It is sorted by camera, which says nothing about size. (2) Each one costs space and slows writes, and many would never be used.

</details>

### 9. Going further

`WITH` gives a subquery a name (a **common table expression**), so a long query reads from top to bottom. A **window function** (SQLite 3.25 or newer) computes a value from related rows and **keeps every row**, where `GROUP BY` would collapse them. In `OVER (...)`, `PARTITION BY` picks the related rows and `ORDER BY` orders them. `LAG` takes a value from the previous row, and `RANK` or `ROW_NUMBER` number the rows.

```python
show(con, """WITH gaps AS (
        SELECT camera_id, taken_on, LAG(taken_on) OVER (PARTITION BY camera_id ORDER BY taken_on) AS previous
        FROM photos WHERE camera_id IS NOT NULL)
    SELECT *, julianday(taken_on) - julianday(previous) AS days
    FROM gaps WHERE previous IS NOT NULL ORDER BY camera_id, taken_on""")
```

```text
camera_id  taken_on    previous    days
1          2030-05-03  2030-05-01  2.0
1          2030-05-09  2030-05-03  6.0
2          2030-05-08  2030-05-02  6.0
```

This gives the days between each photo and the one before it at the same camera (`julianday` turns a date into a day number). The filter on `previous` sits outside because window functions are computed after `WHERE`.

You will also meet an **ORM** (object-relational mapper, such as [SQLAlchemy](https://docs.sqlalchemy.org/en/21/)), which maps classes to tables and objects to rows and writes SQL for you. **NoSQL** databases drop the table model, for instance to store nested documents. A **vector database** stores lists of numbers that describe texts or images ([embeddings](../../deep-learning/text-representations/README.md)) and finds the ones nearest to a query.

**Check yourself:** (1) How many rows does `SELECT camera_id, COUNT(*) OVER () FROM photos` return here? (2) What does `LAG` give for the first row of a partition?

<details><summary>Answers</summary>

(1) Seven, one per photo, each showing 7. (2) `NULL`, since there is no previous row.

</details>

## Mini-project: an experiment tracker

The tracker keeps one row per training run, plus its parameters and final metrics in two child tables. A run is stored in one transaction, so you never get half a run. Save this as `tracker.py`:

```python
"""A small experiment tracker on SQLite (3.37 or newer)."""
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, dataset TEXT NOT NULL) STRICT;
CREATE TABLE IF NOT EXISTS params (
    run_id INTEGER NOT NULL REFERENCES runs ON DELETE CASCADE,
    name TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY (run_id, name)) STRICT;
CREATE TABLE IF NOT EXISTS metrics (
    run_id INTEGER NOT NULL REFERENCES runs ON DELETE CASCADE,
    name TEXT NOT NULL, value REAL NOT NULL, PRIMARY KEY (run_id, name)) STRICT;
"""

def connect(path):
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    return con

def log_run(con, name, dataset, params, metrics):
    """Store a run with its parameters and metrics, all or nothing."""
    with con:
        run_id = con.execute("INSERT INTO runs (name, dataset) VALUES (?, ?)",
                             (name, dataset)).lastrowid
        con.executemany("INSERT INTO params VALUES (?, ?, ?)",
                        [(run_id, key, str(value)) for key, value in params.items()])
        con.executemany("INSERT INTO metrics VALUES (?, ?, ?)",
                        [(run_id, key, value) for key, value in metrics.items()])

def best_per_dataset(con, metric):
    return con.execute("""
        WITH ranked AS (
            SELECT r.dataset, r.name, m.value, ROW_NUMBER() OVER (
                PARTITION BY r.dataset ORDER BY m.value DESC, r.run_id) AS place
            FROM runs AS r JOIN metrics AS m ON m.run_id = r.run_id
            WHERE m.name = ?)
        SELECT dataset, name, value FROM ranked WHERE place = 1 ORDER BY dataset
    """, (metric,)).fetchall()

def runs_without_metrics(con):
    return con.execute("""
        SELECT r.name FROM runs AS r LEFT JOIN metrics AS m ON m.run_id = r.run_id
        WHERE m.run_id IS NULL ORDER BY r.run_id""").fetchall()

def metric_by_param(con, param, metric):
    return con.execute("""
        SELECT r.dataset, p.value, COUNT(*), ROUND(AVG(m.value), 3)
        FROM runs AS r
        JOIN params AS p ON p.run_id = r.run_id AND p.name = ?
        JOIN metrics AS m ON m.run_id = r.run_id AND m.name = ?
        GROUP BY r.dataset, p.value
        ORDER BY r.dataset, CAST(p.value AS REAL)""", (param, metric)).fetchall()
```

`ON DELETE CASCADE` removes a run's parameters and metrics when the run is deleted. `lastrowid` is the number the database gave the new run. `ROW_NUMBER` numbers the runs of each dataset from best to worst, and `run_id` breaks ties. Save this as `use_tracker.py` in the same folder and run `python use_tracker.py`:

```python
import sqlite3
import tracker

con = tracker.connect(":memory:")
runs = [("leaf-1", "leaves", 0.1, 0.71), ("leaf-2", "leaves", 0.01, 0.86),
        ("leaf-3", "leaves", 0.001, 0.80), ("leaf-4", "leaves", 0.01, 0.84),
        ("digit-1", "digits", 0.01, 0.97), ("digit-2", "digits", 0.001, 0.95)]
for name, dataset, lr, accuracy in runs:
    tracker.log_run(con, name, dataset, {"lr": lr}, {"val_accuracy": accuracy})
tracker.log_run(con, "digit-3", "digits", {"lr": 0.1}, {})      # it crashed
try:
    tracker.log_run(con, "digit-4", "digits", {"lr": 1.0},
                    {"val_accuracy": float("nan")})             # training diverged
except sqlite3.IntegrityError as error:
    print("not stored:", error)

print("best:", tracker.best_per_dataset(con, "val_accuracy"))
print("no metrics:", tracker.runs_without_metrics(con))
print(tracker.metric_by_param(con, "lr", "val_accuracy")[2:])   # the leaves rows
con.close()
```

```text
not stored: NOT NULL constraint failed: metrics.value
best: [('digits', 'digit-1', 0.97), ('leaves', 'leaf-2', 0.86)]
no metrics: [('digit-3',)]
[('leaves', '0.001', 1, 0.8), ('leaves', '0.01', 2, 0.85), ('leaves', '0.1', 1, 0.71)]
```

SQLite stores a NaN ("not a number") as `NULL`, so `NOT NULL` rejected it, and the run row inserted a moment earlier was rolled back with it. The queries compare **validation** accuracy, because picking a winner by test accuracy spoils the test set (see [model evaluation](../../machine-learning/knn-and-model-evaluation/README.md)).

## Common mistakes

- **`= NULL`.** It is never true. Use `IS NULL`.
- **Expecting `with con:` to close.** It commits or rolls back, and you still call `close`.
- **Forgetting `PRAGMA foreign_keys = ON`.** Orphan rows appear without any error.
- **Filtering the right table of a `LEFT JOIN` in `WHERE`.** The `NULL` rows fail the test and vanish. Put the condition in `ON`.

## Why this matters for AI/ML

A model usually learns from one table with a row for each thing you predict about. The raw facts sit in several tables, and `LEFT JOIN` with `GROUP BY` turns them into **features**, the input numbers. Filtering and aggregating in the database also means that only the small result is loaded into memory, for example with `pandas.read_sql_query(sql, con)`.

**Label leakage** means that information from after the prediction moment slips into the features. Say you predict, on 5 May, whether each camera will fail in the following week. The **label** is the answer to predict, and the features may use only what was known that day.

```python
show(con, """SELECT c.code, COUNT(p.photo_id) AS all_photos,
        COUNT(CASE WHEN p.taken_on < :today THEN 1 END) AS known_then
    FROM cameras AS c LEFT JOIN photos AS p ON p.camera_id = c.camera_id
    GROUP BY c.camera_id ORDER BY c.camera_id""", {"today": "2030-05-05"})
```

```text
code   all_photos  known_then
north  3           2
pond   2           1
hill   1           1
creek  0           0
```

A camera that broke takes few photos afterwards, so `all_photos` carries information about the answer. It would score well in testing and fail in use. (`CASE` gives `NULL` when the condition is not true, and `COUNT` skips it.) In real systems also ask **when a value was recorded**. A photo from 4 May uploaded on 7 May, or a rating added later, was not available on the 5th, so store a `recorded_at` time.

For a **reproducible split**, remember that with no inherent order, "the first 80 rows" is not a stable training set, and SQLite's `ORDER BY RANDOM()` takes no seed. Select IDs with `ORDER BY` on a unique column, shuffle them in Python with a seed, and **store** in a table which part each ID went to. If photos from one camera look alike, split by camera so that near copies do not land in both parts.

## Summary

Each table holds one kind of thing, keys link them and constraints keep bad values out. `SELECT` filters, groups and joins, while `NULL` makes conditions unknown and joins can repeat rows. Change data inside transactions, pass values through placeholders and index the queries that need it. Next comes [APIs and Web Services](../apis-and-web-services/README.md), for offering data to other programs.

## Further reading

Official documentation and free courses are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): the same ideas on a larger generated dataset.

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 5 | 1. Create and load, 2. NULL surprises, 3. GROUP BY, 4. Joins, 5. Inflated sums |
  | 6 to 9, then AI/ML and mini-project | 6. Rollback, 7. SQL injection, 8. Indexes, 9. Window functions, 10. Leakage by date, 11. Experiment tracker |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems on a speech-recording dataset.
- [Assignment](assignment.md): clean up a climbing gym's records and build a feature table without leakage.

---

[← Previous: Software Design and Patterns](../software-design-and-patterns/README.md) | [Next: APIs and Web Services →](../apis-and-web-services/README.md)
