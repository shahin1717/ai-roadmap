# Assignment: Clean the Sensor Logs

A greenhouse has three temperature and humidity sensors that write one CSV file per day. Some rows arrive broken, and some are sent twice. Build a small package and command-line tool that cleans the files, says what it dropped and why, and writes a JSON report. Plan on two to three hours. It needs only the standard library. Back to the [topic](README.md).

## The data

The data are invented. Save this as `make_logs.py` in an empty folder and run `python make_logs.py`. It creates `sensor_logs/` with three files and prints how many problems of each kind it planted. Each broken row has exactly one problem.

```python
import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

HEADER = ["sensor_id", "timestamp", "temperature_c", "humidity_pct"]


def make_logs(folder="sensor_logs", seed=11):
    """Write three daily CSV files and return how many problems of each kind were planted."""
    rng = random.Random(seed)
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    planted = dict.fromkeys(["wrong_columns", "missing_value", "bad_timestamp",
                             "bad_number", "out_of_range", "duplicate"], 0)

    for day in (1, 2, 3):
        rows, repeats = [], []
        for step in range(144):                      # one reading every 10 minutes
            when = datetime(2026, 3, day) + timedelta(minutes=10 * step)
            for sensor in ("s01", "s02", "s03"):
                row = [sensor, when.isoformat(),
                       f"{rng.gauss(21, 2):.2f}", f"{rng.uniform(35, 60):.1f}"]
                roll = rng.random()
                if roll < 0.02:
                    row[rng.randrange(4)] = ""
                    planted["missing_value"] += 1
                elif roll < 0.03:
                    row[rng.choice([2, 3])] = rng.choice(["ERR", "--", "21,5"])
                    planted["bad_number"] += 1
                elif roll < 0.04:
                    row[1] = rng.choice(["yesterday", "2026-03-99T10:00:00"])
                    planted["bad_timestamp"] += 1
                elif roll < 0.05:
                    column, value = rng.choice([(2, "-999"), (2, "999.0"), (3, "140.0"), (3, "nan")])
                    row[column] = value
                    planted["out_of_range"] += 1
                elif roll < 0.06:
                    row = row[:rng.randint(2, 3)] if rng.random() < 0.7 else row + ["extra"]
                    planted["wrong_columns"] += 1
                elif rng.random() < 0.02:            # a good row that gets sent twice
                    repeats.append(row)
                    planted["duplicate"] += 1
                rows.append(row)

        with open(folder / f"day{day}.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(HEADER)
            writer.writerows(rows + repeats)
    return planted


if __name__ == "__main__":
    print("planted:", make_logs())
```

```text
planted: {'wrong_columns': 12, 'missing_value': 17, 'bad_timestamp': 12, 'bad_number': 15, 'out_of_range': 5, 'duplicate': 17}
```

## What to build

A package folder beside `make_logs.py`:

```text
sensorclean/
    __init__.py     empty
    __main__.py     the command line: argparse, logging, writing the report
    reader.py       a generator that yields rows from every file
    rules.py        a function that checks one row
```

A file called `__main__.py` is what runs when you type `python -m sensorclean`. Inside the package, import a neighbour with a leading dot, as in `from .rules import check_row`.

```bash
python -m sensorclean sensor_logs --report report.json --clean clean.csv
```

## Tasks

1. **Read.** In `reader.py`, write a generator that yields the file name, line number and list of fields for every data row in every `*.csv` file of the folder, in file-name order. `Path.glob` finds the files. Read one row at a time.
2. **Check.** In `rules.py`, return a clean record for a good row and raise `ValueError` with one of these reasons for a bad one:

   | Reason | The row |
   |---|---|
   | `wrong_columns` | does not have exactly four fields |
   | `missing_value` | has an empty field |
   | `bad_timestamp` | has a time that `datetime.fromisoformat` rejects |
   | `bad_number` | has a temperature or humidity that `float` rejects |
   | `out_of_range` | has a temperature outside -40 to 60, or a humidity outside 0 to 100 |

3. **Remove repeats.** A good row with the same sensor and timestamp as an earlier good row, in any file, is a `duplicate`. Decide which container remembers what you have seen.
4. **Log and count.** For every dropped row, log a warning with the file, line number and reason.
5. **Write.** Put the good rows in the clean CSV. Put a report in JSON with `files`, `rows_read`, `rows_kept`, `dropped` (a count per reason) and `sensors` (for each sensor the `count`, `temp_min`, `temp_max` and `temp_mean`). Keep running totals; do not store all rows to compute them.
6. **Fail clearly.** A folder that does not exist, a folder without CSV files, or a file with an unexpected header should end the program with a short message and a non-zero exit code. `parser.error(message)` does both.
7. **Tidy up.** Give each function type hints and a one-line docstring. Use no bare `except`.

## Check your work

- `rows_read` equals `rows_kept` plus the sum of the `dropped` counts.
- The `dropped` counts equal the planted counts. Call `make_logs(seed=3)` and `make_logs(seed=42)` as well, and compare again. Do not let your tool read the planted counts.
- `clean.csv`, fed back through your tool from a folder of its own, drops nothing.
- Run the tool on an empty folder and read the message.

## What to hand in

The `sensorclean/` folder, the `report.json` from seed 11, and a few sentences: which problem was most common, why the duplicate check needs memory that grows, and what else you would check for real sensors.

## Stretch (optional)

- Add `--strict`, which stops at the first bad row with a message naming the file and line.
- Report the longest gap between two good readings of each sensor.
- Make the temperature limits options with defaults.
