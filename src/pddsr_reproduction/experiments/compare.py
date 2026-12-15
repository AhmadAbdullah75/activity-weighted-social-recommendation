import csv
import json
from pathlib import Path


def compare(root, metric_files=()):
    root = Path(root)
    measured = {}
    for path in metric_files:
        item = json.loads(Path(path).read_text())
        if item.get('run_kind') != 'full' or item.get('partition') != 'test':
            raise ValueError('Final comparisons require full-run test metrics; no smoke/pilot substitution')
        if item.get('training_status')!='completed':
            raise ValueError('Comparisons require scientifically completed measured runs')
        if item['dataset'] in measured:
            raise ValueError('One explicit run per dataset supported; do not silently average distinct protocols')
        measured[item['dataset']] = item
    published = list(csv.DictReader((root/'reference/published_results.csv').open(encoding='utf-8')))
    for ds in ['ciao','epinions']:
        for metric in ['Precision','MAP']:
            published.append(dict(dataset=ds,metric=metric,K='10',published_value='',scale='fraction'))
    output = root/'outputs/comparisons'
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for row in published:
        ds, metric, k = row['dataset'], row['metric'], row['K']
        definitions = ['standard','literal'] if metric == 'NDCG' else ['published_equation']
        for definition in definitions:
            name = metric + (f'_{definition}' if metric == 'NDCG' else '') + (f'@{k}' if k else '')
            run = measured.get(ds)
            value = run['metrics'].get(name) if run else None
            pub = float(row['published_value']) if row['published_value'] else None
            diff = value-pub if value is not None and pub is not None else None
            results.append(dict(dataset=ds, preparation_split_id=run['preparation_id'] if run else 'pending',
                metric=metric,K=k,definition=definition,published_value=pub if pub is not None else 'not reported',
                reproduced_value=value if value is not None else 'pending',
                signed_difference=diff if diff is not None else '',absolute_difference=abs(diff) if diff is not None else '',
                relative_difference_percent=100*diff/pub if diff is not None and pub else '',
                percentage_point_difference=100*diff if diff is not None and k else '',
                better_direction='lower' if metric in ['MAE','RMSE'] else 'higher',
                units=row['scale'],run_count=run['run_count'] if run else 0,uncertainty='not available',
                protocol_match='unmatched raw-data reconstruction' if run else 'pending full training',
                deviations='undocumented paper preprocessing; reconstructed Transformer; NDCG ambiguity; case weighting',
                checkpoint=run['checkpoint'] if run else ''))
            results[-1]['ranking_population']=run.get('ranking_label','') if run else 'pending'
            results[-1]['training_overlap_cases_included']=run.get('ranking_training_overlap_cases','') if run else ''
    def write(path, rows):
        with path.open('w',newline='',encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(results[0]))
            w.writeheader()
            w.writerows(rows)
    write(output/'combined_published_vs_reproduced.csv', results)
    for ds in ['ciao','epinions']:
        write(output/f'{ds}_published_vs_reproduced.csv', [x for x in results if x['dataset']==ds])
    (output/'reproduction_analysis.md').write_text(
        '# Descriptive comparison status\n\n'+
        ('Measured full-run test metrics supplied for: '+', '.join(measured)+'.\n' if measured else
         'Full training and final evaluation have not run. Reproduced cells are pending; no smoke or pilot value is substituted.\n')+
        '\nNo exact reproduction claim is supported. Both datasets differ from Table2; the paper does not give a preprocessing recipe. '
        'Epinions release provenance remains unverified. Raw row splits permit repeated-pair overlap. '
        'Every held-out row (including zeros) is an assumed implicit positive and repeated rows add weight. '
        'Transformer internals/smoothing/pruning details are documented choices. The literal NDCG formula conflicts with Table5 under its one-positive protocol. '
        'Standard NDCG is separately labeled and not called the authors\' verified implementation.\n\n'
        'Investigate differences in this order: data identity, preparation/repeats, splits/cold nodes, candidates/positives, metrics/scale, architecture/loss, hyperparameters/refresh, selection, numerical randomness. '
        'No statistical significance can be inferred from a single reconstruction and an estimate without uncertainty. '
        'Differences are reproduced minus published; ranking fraction differences and percentage points are distinct from relative percent.\n',encoding='utf-8')
    return output
