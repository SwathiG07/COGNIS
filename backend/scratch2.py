import sqlite3
import json
from collections import defaultdict

conn = sqlite3.connect('data/cognis.db')
rows = conn.execute('SELECT r.id, r.status, d.explainability_json, d.executive_summary_json FROM pipeline_runs r JOIN datasets d ON r.dataset_id = d.id').fetchall()
masked = [r[0] for r in rows if r[1] == 'completed' and (not r[2] or not r[3])]

events = conn.execute('SELECT run_id, event_type FROM run_events WHERE run_id IN (' + ','.join('?'*len(masked)) + ')', masked).fetchall()
run_evs = defaultdict(list)
for r, e in events:
    run_evs[r].append(e)

missing_evaluation = []
missing_earlier = []
for r in masked:
    evs = run_evs[r]
    if 'EVALUATION_COMPLETED' not in evs:
        missing_evaluation.append(r)
    if 'PROFILE_COMPLETED' not in evs and 'PROFILER_COMPLETED' not in evs:
        missing_earlier.append(r)

print('Total masked runs:', len(masked))
print('Masked runs missing EVALUATION_COMPLETED:', len(missing_evaluation))
print('Masked runs missing earlier nodes:', len(missing_earlier))

conn.close()
