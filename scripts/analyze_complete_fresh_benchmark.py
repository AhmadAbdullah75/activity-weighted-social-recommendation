"""Frozen-prediction comparison and exploratory paired-user uncertainty analysis."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/revision_v3/fresh_benchmark'
SOURCES=(
    ('project_archive/track_b/revision_v3/confirmation_seed271828/friend_confirmation_results.zip','f6d9d0e7b3b458b0b1d296e89c692ab4bf2d0b952a43bf8eeae884cc9a1f3b35'),
    ('project_archive/track_b/revision_v3/fresh_baselines_seed271828/fresh_baselines_seed271828_results.zip','cc6cb69e3fadbb0ad6bbb9d68eb91fbcef3f2d0e62ce3cbc7e42908f5747a00f'),
    ('project_archive/track_b/revision_v3/fresh_basepaper_seed271828/fresh_basepaper_seed271828_results.zip','abaf3a60150b9a26312482c46c53569113922ff4bb8a22539a9c5b4c2ac98839'),
)


def main():
    exports={}
    for name,expected in SOURCES:
        path=ROOT/name;assert sha256(path.read_bytes()).hexdigest()==expected
        with ZipFile(path) as z:
            for member in z.namelist():
                if member.endswith('_test.json'):
                    report=json.loads(z.read(member));exports[member[:-10]]=report
                    if member=='diffnetpp_test.json':
                        exports.update(report['friend_variants'])
    proposed=exports['activity_weighted_friend_memory']['per_user']
    users=[r['user'] for r in proposed];assert len(users)==6330
    values=np.array([r['ndcg@20'] for r in proposed],dtype=np.float64)
    records=[];replicates=10000
    for number,method in enumerate(('lightgcn','diffnetpp','svdpp','neumf','trustmf','graphrec','pddsr_base','uniform_friend_memory')):
        rows=exports[method]['per_user'];assert [r['user'] for r in rows]==users
        differences=values-np.array([r['ndcg@20'] for r in rows],dtype=np.float64)
        observed=float(differences.mean());rng=np.random.default_rng([20261125,number])
        bootstrap=[];extreme=0;nonzero=differences[differences!=0]
        for start in range(0,replicates,64):
            count=min(64,replicates-start)
            ids=rng.integers(len(users),size=(count,len(users)))
            bootstrap.extend(differences[ids].mean(axis=1).tolist())
            signs=2*rng.integers(2,size=(count,len(nonzero)),dtype=np.int8)-1
            null=(signs*nonzero).sum(axis=1)/len(users)
            extreme+=int((abs(null)>=abs(observed)).sum())
        records.append(dict(comparator=method,mean_ndcg20_difference=observed,
            paired_user_bootstrap_95_interval=np.quantile(bootstrap,[.025,.975]).tolist(),
            paired_sign_flip_two_sided_p=(extreme+1)/(replicates+1),
            users_improved=int((differences>1e-12).sum()),users_declined=int((differences < -1e-12).sum()),
            users_tied=int((abs(differences)<=1e-12).sum())))
    running=0.
    for i,row in enumerate(sorted(records,key=lambda r:r['paired_sign_flip_two_sided_p'])):
        running=max(running,(len(records)-i)*row['paired_sign_flip_two_sided_p'])
        row['holm_adjusted_p']=min(1.,running)
    report=dict(status='completed',metric='user-macro test NDCG@20',seed=271828,test_users=6330,
        resampling_seed=20261125,replicates=replicates,analyses=records,
        analysis_specified_after_test=True,
        qualification='Exploratory uncertainty analysis of fixed predictions. Resampling treats users as exchangeable and sign flips assume the corresponding paired null; social-network dependence can invalidate nominal intervals/p-values. One split is not independent-data or multiple-split confirmation. Do not infer that every user benefits.',
        no_new_model_training_or_test_inference=True)
    (OUT/'paired_uncertainty.json').write_text(json.dumps(report,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    comparison=json.loads((OUT/'comparison.json').read_text())
    labels={'proposed':'Proposed item-memory method','lightgcn':'LightGCN','diffnetpp':'DiffNet++','neumf':'NeuMF','pddsr_base':'PDDSR reconstruction','svdpp':'SVD++','trustmf':'TrustMF','graphrec':'GraphRec'}
    ordered=sorted(comparison['metrics'],key=lambda m:-comparison['metrics'][m]['ndcg@20'])
    scores=[comparison['metrics'][m]['ndcg@20'] for m in ordered]
    fig,ax=plt.subplots(figsize=(9,5.6))
    colors=['#207c57' if m=='proposed' else '#d39b3a' if m=='pddsr_base' else '#7891a8' for m in ordered]
    ax.barh([labels[m] for m in ordered],scores,color=colors,height=.65)
    ax.invert_yaxis();ax.set_xlim(0,max(scores)*1.22)
    for i,value in enumerate(scores):ax.text(value+.0004,i,f'{value:.6f}',va='center',fontsize=10)
    ax.set_xlabel('User-macro NDCG@20');ax.set_title('Ciao test split 271828 — 6,330 eligible users',pad=14)
    ax.xaxis.grid(True,alpha=.2);ax.set_axisbelow(True)
    for side in ('top','right','left'):ax.spines[side].set_visible(False)
    fig.subplots_adjust(left=.32,right=.98,top=.87,bottom=.18)
    fig.text(.04,.04,'One fixed cleaned-Ciao split; implemented configurations.\nPDDSR denotes the documented reconstruction, not verified author code.',fontsize=9,color='#444444')
    for suffix in ('png','svg'):fig.savefig(OUT/f'test_ndcg20_comparison.{suffix}',dpi=200)
    plt.close(fig)
    print(json.dumps(dict(status='passed',paired_analyses=len(records),sources_sha256_verified=True,
        primary_point_estimate_gain_over_every_compared_method=all(r['mean_ndcg20_difference']>0 for r in records)),indent=2))


if __name__=='__main__':main()
