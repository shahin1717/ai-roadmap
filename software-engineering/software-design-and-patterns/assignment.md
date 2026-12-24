# Assignment: A Data-Quality Checker That Can Grow

An animal shelter records every animal it takes in. Some entries have typing mistakes, and the mistakes matter, because a wrong weight can mean a wrong dose of medicine. You will build a small tool that reads the records, applies checks and reports what it finds. The point of the exercise is the second stage, where you add to the tool and see how much of it you have to edit. It needs only the standard library. Back to the [topic](README.md).

## The data

The data are invented. Save this as `make_data.py` in an empty folder and run it once. It writes `shelter_intake.csv` and `partner_intake.json`, both with a few mistakes on purpose.

```python
import csv
import json
import random


def make_data(seed=11, n=40):
    rng = random.Random(seed)
    weights = {"dog": (4, 45), "cat": (2, 8), "rabbit": (1, 4)}
    rows = []
    for i in range(n):
        species = rng.choice(["dog", "cat", "cat", "rabbit"])
        rows.append({"animal_id": f"A{i:03d}", "species": species,
                     "weight_kg": round(rng.uniform(*weights[species]), 1),
                     "intake_date": f"2030-04-{rng.randint(1, 28):02d}",
                     "kennel": f"K{rng.randint(1, 25):02d}"})
    rows[4]["weight_kg"] = ""
    rows[9]["weight_kg"] = -3.0
    rows[15]["species"] = "dgo"
    rows[22]["animal_id"] = rows[21]["animal_id"]
    rows[30]["weight_kg"] = "heavy"
    with open("shelter_intake.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    partner = []
    for i in range(10):
        species = rng.choice(["dog", "cat"])
        partner.append({"ref": f"P{i:03d}", "animal": species.title(),
                        "grams": int(rng.uniform(*weights[species]) * 1000),
                        "arrived": f"2030-04-{rng.randint(1, 28):02d}",
                        "pen": f"K{rng.randint(1, 6):02d}"})
    partner[2]["grams"] = 0
    partner[6]["ref"] = "A003"
    with open("partner_intake.json", "w", encoding="utf-8") as f:
        json.dump(partner, f, indent=1)


make_data()
```

## Stage 1: the shelter file

Use only `shelter_intake.csv`. Put your code in these files.

| File | Holds |
|---|---|
| `core.py` | the record types and a function that loads from all sources, applies all rules and hands the findings to all notifiers |
| `sources.py` | how to read each kind of input |
| `rules.py` | the checks |
| `notifiers.py` | the ways of reporting |
| `app.py` | the configuration and the one place where parts are built |

1. **Draw first.** Before you write code, draw a Mermaid diagram with one box per file and an arrow for each "depends on". No arrow may leave `core.py` towards your other files.
2. **Record two decisions.** Write two short decision records, each with context, decision, alternatives and consequences.
   - Does a rule receive one record at a time, or all of them? Think about duplicates.
   - What happens to a value that cannot be read, such as a weight of `heavy`? Refuse it in the source, or let a rule report it?
3. **The core.** It must not open files, print, or name any particular source, rule or notifier.
4. **Three rules.** Report a weight that is missing, unreadable or not positive; a species other than dog, cat or rabbit; and an animal id that appears a second time.
5. **Two notifiers.** One prints a summary with a count per rule. One writes every finding to a text file, naming the rule and the animal.
6. **Wiring.** In `app.py`, build sources, rules and notifiers from a configuration dictionary through registries. An unknown name must give an error that lists the valid ones.
7. **Check the core alone.** In a separate script, run your core on records you type by hand, with a list collecting what the notifier receives. No files.

With the three rules you should get 5 findings: 3 about weight, 1 about species and 1 duplicate.

## Stage 2: grow it

Save your work before you start, with a [git commit](../git-and-github/README.md) or a copy of the folder.

- A partner clinic sends `partner_intake.json`. Its field names differ, the species are capitalised and weights are in grams. Add it as a second source, checked together with the shelter file.
- The shelter wants to know about crowding. Add a rule that reports every kennel holding more than 3 animals, with the limit set in the configuration.

With both sources and all four rules you should get 10 findings: 4 about weight, 1 about species, 2 duplicates and 3 crowded kennels.

Then report which files changed (`git diff --stat` will tell you). If `core.py` is among them, explain what forced the change and how you would design it differently.

## What to hand in

Your five files, the check script, the diagram, the two decision records and a few sentences about stage 2.

## Stretch (optional)

- Add a notifier that stays silent when there are fewer findings than a threshold from the configuration.
- Give findings a severity, and let one notifier show only serious ones. Which files did this touch, and why more than before?
- Write a decorator that times each rule, and apply it without editing the rule functions themselves.
