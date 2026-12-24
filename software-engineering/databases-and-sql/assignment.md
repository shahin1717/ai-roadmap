# Assignment: Sort Out the Climbing Gym's Records

A climbing gym has half a year of records on sign-ups, visits, payments and cancellations. Nothing checked them on the way in, so some rows are wrong. You will design a database that refuses the bad rows, answer the owner's questions, speed up a slow report and build a table for predicting who will leave. Plan on two to three hours. It needs only the standard library. Back to the [topic](README.md).

## The data

The gym and its data are invented. Save this as `make_gym.py` in an empty folder and run `python make_gym.py`. It creates `gym_raw.db` with four unchecked tables and prints their sizes.

```python
"""Create gym_raw.db: invented, unchecked records of a climbing gym."""
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

START, END = date(2030, 1, 1), date(2030, 6, 30)
PLANS = {"offpeak": 20, "standard": 35, "unlimited": 50}


def day_between(rng, first, last):
    return first + timedelta(days=rng.randrange((last - first).days + 1))


def make_gym(path="gym_raw.db", seed=5):
    rng = random.Random(seed)
    members, visits, payments, cancellations = [], [], [], []

    for member_id in range(1, 1201):
        joined = day_between(rng, START, date(2030, 3, 15))
        plan = rng.choice(list(PLANS))
        members.append((member_id, f"climber{member_id:04d}@example.com", plan, joined.isoformat()))

        cancelled = None
        if rng.random() < 0.3:
            cancelled = day_between(rng, joined + timedelta(days=30), END)
            cancellations.append((member_id, cancelled.isoformat()))

        visits_per_day = rng.uniform(0.05, 0.45)
        day = joined
        while day <= (cancelled or END):
            fading = cancelled is not None and (cancelled - day).days < 45
            if rng.random() < visits_per_day * (0.3 if fading else 1):
                minutes = None if rng.random() < 0.03 else rng.randint(30, 180)
                visits.append((member_id, day.isoformat(), minutes))
            day += timedelta(days=1)

        day = joined
        while day <= END and (cancelled is None or day < cancelled):
            payments.append((member_id, day.isoformat(), PLANS[plan]))
            day += timedelta(days=30)
        if cancelled is not None:                    # an exit fee on the last day
            payments.append((member_id, cancelled.isoformat(), 10))

    # planted problems
    for i in range(15):                              # second sign-up, same email
        original = rng.choice(members[:1200])
        members.append((1201 + i, original[1].upper(), "standard", "2030-03-20"))
    for i in range(6):                               # a plan that does not exist
        members.append((1216 + i, f"walkin{i}@example.com", "standrad", "2030-03-21"))
    for _ in range(40):                              # member numbers nobody has
        visits.append((rng.randint(5000, 5999), day_between(rng, START, END).isoformat(), 60))
    for _ in range(25):                              # impossible lengths
        member_id, day, _ = rng.choice(visits[:20000])
        visits.append((member_id, day, rng.choice([-30, 0, 1440])))
    for row in rng.sample(payments, 30):             # charged twice
        payments.append(row)
    for _ in range(8):                               # negative amounts
        payments.append((rng.randint(1, 1200), "2030-07-01", -35))
    for row in rng.sample(cancellations, 12):        # card left active after leaving
        later = date.fromisoformat(row[1]) + timedelta(days=rng.randint(1, 20))
        visits.append((row[0], later.isoformat(), 75))

    rng.shuffle(visits)
    Path(path).unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE raw_members (member_id, email, plan, joined_on);
        CREATE TABLE raw_visits (visit_id INTEGER PRIMARY KEY, member_id, visited_on, minutes);
        CREATE TABLE raw_payments (payment_id INTEGER PRIMARY KEY, member_id, paid_on, amount);
        CREATE TABLE raw_cancellations (member_id, cancelled_on);
    """)
    with con:
        con.executemany("INSERT INTO raw_members VALUES (?, ?, ?, ?)", members)
        con.executemany("INSERT INTO raw_visits (member_id, visited_on, minutes) "
                        "VALUES (?, ?, ?)", visits)
        con.executemany("INSERT INTO raw_payments (member_id, paid_on, amount) "
                        "VALUES (?, ?, ?)", payments)
        con.executemany("INSERT INTO raw_cancellations VALUES (?, ?)", cancellations)
    for table in ["raw_members", "raw_visits", "raw_payments", "raw_cancellations"]:
        print(table, con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    con.close()


if __name__ == "__main__":
    make_gym()
```

```text
raw_members 1221
raw_visits 36363
raw_payments 6045
raw_cancellations 338
```

The rules the data should obey:

- There are three plans with monthly fees: `offpeak` 20, `standard` 35, `unlimited` 50.
- Each member has a number, an email address, a plan and a joining date. An address may be registered once, whatever its letter case. When two sign-ups share an address, the one with the lower member number is the real one.
- A visit belongs to an existing member and lasts 1 to 600 minutes. The length is `NULL` when the member forgot to check out, which is allowed.
- A payment belongs to an existing member, is a positive amount, and happens at most once per member per day. A member who cancels pays a closing fee of 10 on the day they leave.
- A member cancels at most once.

## Tasks

1. **Design.** Create `gym.db` with tables `plans`, `members`, `visits`, `payments` and `cancellations`. Choose types, keys, foreign keys and constraints so that the database itself enforces every rule above. Use `STRICT` tables and turn foreign keys on.
2. **Load.** Copy the raw rows into your tables, members first and in member number order. Catch `sqlite3.IntegrityError` for each row and count the refusals per table. Do the whole load in one transaction.
3. **Answer.** Write one query for each question. Save them in a file, each with a comment that says what it answers.
   1. How many members are on each plan?
   2. How much money came in during each month?
   3. How many members never visited?
   4. Which five members visited most often? Break ties by member number.
   5. For each plan, what is the mean visit length (one decimal), and how many visits have no length?
   6. How many visits are dated after the member's cancellation, and by how many members? Your constraints could not catch these.
   7. How many members visited at least 12 times in March 2030?
   8. For each plan, how much money came in and how many visits were made? Give both in one result.
   9. For each plan, which member spent the most minutes climbing? Use a window function.
   10. For each plan, what share of members has cancelled (three decimals)?
4. **Speed up.** This report is slow on your new database. Print its plan and time it, add one index, and do both again. Check that the rows are the same.

   ```sql
   SELECT m.member_id,
       (SELECT COUNT(*) FROM visits AS v WHERE v.member_id = m.member_id) AS visits
   FROM members AS m ORDER BY m.member_id
   ```

5. **Build features.** The gym wants to know on 1 April 2030 who will cancel during April. Create a table `features` with one row for every member who had joined before that date and had not cancelled before it:

   | Column | Meaning |
   |---|---|
   | `member_id`, `plan` | who |
   | `visits_30d` | visits from 2030-03-02 to 2030-03-31 |
   | `days_since_visit` | days from the last visit before 1 April to 1 April, `NULL` if none |
   | `paid_before` | money paid before 1 April |
   | `cancelled_next` | 1 if the member cancelled from 2030-04-01 to 2030-04-30, else 0 |

6. **Catch the leak.** Compute two more columns for the same members without any date condition: visits ever and closing fees paid ever. Compare their averages between the two values of `cancelled_next`, and explain why a model must not use them.
7. **Split.** Put a quarter of the members in a test set with a seed, and store the assignment in a table.

## Check your work

- The load refuses 21 rows of members, 65 of visits, 38 of payments and none of cancellations. Your tables then hold 1200, 36298, 6007 and 338 rows.
- Question 1 gives 393, 424 and 383 for `offpeak`, `standard` and `unlimited`. Question 3 gives 12, question 6 gives 12 visits by 12 members, and question 7 gives 180.
- Question 8 gives 38470 and 11966 for `offpeak`, 71110 and 12743 for `standard`, and 91210 and 11589 for `unlimited`. Totals in the millions mean that a join has multiplied your rows.
- Question 10 gives 0.272, 0.295 and 0.277 for the three plans in the same order.
- The slow report returns 1200 rows whose counts add up to 36298, and your index changes `SCAN v` in the plan into a `SEARCH`.
- `features` has 1134 rows, of which 74 have `cancelled_next` equal to 1. Mean `visits_30d` is 7.16 for those who stayed and 2.91 for those who left.

## What to hand in

Your loading script, the queries, the code that builds `features`, and a few sentences: which rule was broken most often, what the leaky columns showed, and one problem that no constraint of yours could catch.

## Stretch (optional)

- Write `features_as_of(con, day)` that builds the same columns for any date, passing the date as a parameter. Use it for 1 March and compare the share of positives.
- Add a `recorded_on` column to `visits` and explain how the feature query would change if rows could arrive days late.
