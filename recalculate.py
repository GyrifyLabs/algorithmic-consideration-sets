"""Recalculate the WP-2026-01 shortlist findings offline."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
import pandas as pd
from shortlist_stats import KEY, summarize, boot
from membership import descriptives, split

root = Path(__file__).resolve().parent
output = Path('generated')
output.mkdir(exist_ok=True)
slots = pd.read_csv(root/'ranked-inputs.csv', keep_default_na=False)
assert set(slots.cohort) == {'strict','primary','recovered_table'}
assert not slots.duplicated(KEY+['rank']).any()
assert slots.entity.ne('').all()
planned = pd.read_json(root/'prompts.json')[['scenario_id','domain']]
for name, data in [
    ('main',slots.loc[slots.cohort.ne('recovered_table')]),
    ('terminal',slots.loc[slots.cohort.eq('strict')]),
    ('gpt_tables',slots),
]:
    path=output/name
    if path.exists():
        raise SystemExit(f'Move or rename {path} before rerunning.')
    summarize(data, planned, path)
    sc=pd.read_csv(path/'h2_scenarios.csv')
    valid=sc.dropna(subset=['cross_rbo','within_rbo'])
    paired=[]
    for (model, condition), g in valid.groupby(['model','condition']):
        d=(g.cross_rbo-g.within_rbo).to_numpy()
        lo,hi=boot(d,np.median)
        nl,nh=boot(g.within_rbo,np.median)
        paired.append((model,condition,np.median(d),lo,hi,nl,nh))
    pd.DataFrame(paired, columns=['model','condition','paired_median_diff','paired_ci_low','paired_ci_high','neutral_ci_low','neutral_ci_high']).to_csv(path/'paired_intervals.csv',index=False)
    cells=pd.read_csv(path/'h1_cells.csv')
    cols=['cr3','gini']
    cells.groupby('model_label')[cols].quantile([.25,.75]).to_csv(path/'neutral_concentration_quartiles.csv')
    crm=data.loc[(data.scenario_id=='B2B-01') & (data['rank']==1)]
    crm.groupby(['model_label','condition','entity']).size().rename('times_ranked_first').to_csv(path/'crm_first_choices.csv')
    print(f"{name}: {data.groupby(KEY).ngroups:,} retained draws; {len(data):,} ranked slots.")
    if name=='main':
        primary=path/'shortlists.csv'
        data.drop(columns='cohort').to_csv(primary,index=False)
        draws,groups=split(primary)
        primary.unlink()
        result=descriptives(groups)
        (output/'exploratory_membership.json').write_text(json.dumps(result,indent=2)+'\n')
print(f'Recalculated results are in {output}/.')
