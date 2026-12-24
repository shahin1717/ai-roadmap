# Resources: Databases and SQL

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| [*SQLBolt*](https://sqlbolt.com/) | Lessons 1 to 12 (queries, joins, `NULL`, aggregates, order of execution) and 13 to 18 (changing data and tables), each with exercises in the browser | Sections 2 to 6 |
| Zi Chong Kao, [*Select Star SQL*](https://selectstarsql.com/) | Chapters 1 to 4: rows, aggregates, groups, joins | Sections 3 to 5, on one real dataset |
| The Carpentries, [*Databases and SQL*](https://swcarpentry.github.io/sql-novice-survey/) | [Missing data](https://swcarpentry.github.io/sql-novice-survey/05-null.html), [Combining data](https://swcarpentry.github.io/sql-novice-survey/07-join.html), [Programming with Python](https://swcarpentry.github.io/sql-novice-survey/10-prog.html) | Sections 3, 5 and 7, using SQLite |
| PostgreSQL Global Development Group, [*PostgreSQL Tutorial*](https://www.postgresql.org/docs/current/tutorial.html) | Ch. 2 The SQL Language, Ch. 3 Advanced Features (3.3 Foreign Keys, 3.4 Transactions, 3.5 Window Functions) | The same ideas on a server database |
| Markus Winand, [*Use The Index, Luke*](https://use-the-index-luke.com/) | [Anatomy of an index](https://use-the-index-luke.com/sql/anatomy), [The WHERE clause](https://use-the-index-luke.com/sql/where-clause) | Section 8, in depth |

## Look up

- Python documentation: [`sqlite3`](https://docs.python.org/3/library/sqlite3.html), including placeholders, row factories and transaction control.
- SQLite: [the SQL it understands](https://www.sqlite.org/lang.html), [datatypes](https://www.sqlite.org/datatype3.html), [`STRICT` tables](https://www.sqlite.org/stricttables.html), [foreign keys](https://www.sqlite.org/foreignkeys.html), [`NULL` handling](https://www.sqlite.org/nulls.html).
- SQLite: [transactions](https://www.sqlite.org/lang_transaction.html), [UPSERT](https://www.sqlite.org/lang_upsert.html), [window functions](https://www.sqlite.org/windowfunctions.html), [`EXPLAIN QUERY PLAN`](https://www.sqlite.org/eqp.html), [query planning with indexes](https://www.sqlite.org/queryplanner.html).
- PostgreSQL: [constraints](https://www.postgresql.org/docs/current/ddl-constraints.html) and [how it handles concurrent access](https://www.postgresql.org/docs/current/mvcc-intro.html).

## Going further

- [Appropriate uses for SQLite](https://www.sqlite.org/whentouse.html): when a server database is the better choice.
- [Quirks, caveats and gotchas in SQLite](https://www.sqlite.org/quirks.html): where it differs from other databases.
- OWASP, [*SQL Injection Prevention Cheat Sheet*](https://cheatsheetseries.owasp.org/cheatsheets/SQL_Injection_Prevention_Cheat_Sheet.html).
- [Apache Parquet documentation](https://parquet.apache.org/docs/): the column-by-column file format.
- [`pandas.read_sql_query`](https://pandas.pydata.org/docs/reference/api/pandas.read_sql_query.html): a query result as a data frame.
- scikit-learn, [*Common pitfalls and recommended practices*](https://scikit-learn.org/stable/common_pitfalls.html): data leakage and controlling randomness.
- [SQLAlchemy documentation](https://docs.sqlalchemy.org/en/21/): a widely used ORM and SQL toolkit for Python.

## Where this topic is used later

- [APIs and Web Services](../apis-and-web-services/README.md)
- [Data Cleaning](../../machine-learning/data-cleaning/README.md)
