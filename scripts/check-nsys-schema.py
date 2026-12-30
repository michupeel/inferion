#!/usr/bin/env python3
"""Quick check of Nsight trace database schema and kernel names."""

import sqlite3
from pathlib import Path

trace_path = Path("benchmarks/results/profiling/baseline-mtp_2026-12-08T19-53-54/nsys-trace.sqlite")

conn = sqlite3.connect(str(trace_path))
cursor = conn.cursor()

# Find string tables
cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE '%String%'")
tables = cursor.fetchall()
print('String-related tables:', [t[0] for t in tables])

# Check StringIds table structure if it exists
if tables:
    table_name = tables[0][0]
    cursor.execute(f'PRAGMA table_info({table_name})')
    cols = cursor.fetchall()
    print(f'\n{table_name} columns:')
    for c in cols:
        print(f'  {c[1]} ({c[2]})')

# Get sample kernel names by joining with StringIds
print('\nTop kernels by call count:')
query = """
SELECT 
    k.shortName,
    s.value as short_name_str,
    COUNT(*) as cnt
FROM CUPTI_ACTIVITY_KIND_KERNEL k
LEFT JOIN StringIds s ON k.shortName = s.id
GROUP BY k.shortName, s.value
ORDER BY cnt DESC
LIMIT 15
"""

cursor.execute(query)
rows = cursor.fetchall()
for row in rows:
    print(f'  ID {row[0]}: {row[1]} ({row[2]} calls)')

conn.close()