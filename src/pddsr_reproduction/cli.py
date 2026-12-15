import argparse
import json
from pathlib import Path
import yaml


def main(argv=None):
    parser = argparse.ArgumentParser(description='PDDSR approved raw-data baseline reconstruction')
    parser.add_argument('--root',type=Path,default=Path.cwd())
    sub = parser.add_subparsers(dest='operation',required=True)
    for name in ['audit','prepare','candidates','smoke','train','evaluate','preflight']:
        p = sub.add_parser(name)
        p.add_argument('--dataset',choices=['ciao','epinions','both'],default='both')
        if name in ['prepare','candidates']:
            p.add_argument('--seed',type=int,default=42)
        if name in ['smoke','train','evaluate']:
            p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
        if name in ['smoke','train','preflight']:
            p.add_argument('--config',type=Path)
        if name in ['train','evaluate','preflight']:
            p.add_argument('--execution',type=Path,help='Equivalent execution packing JSON only')
        if name == 'train':
            p.add_argument('--run-kind',choices=['full','pilot'],default='full')
            p.add_argument('--max-steps',type=int)
            p.add_argument('--resume',type=Path)
            p.add_argument('--social-batch',type=int,help='Explicit pilot resource deviation only')
            p.add_argument('--durable-dir',type=Path)
            p.add_argument('--epochs-this-session',type=int,help='Pause after this many complete epochs; scientific cap remains100')
        if name == 'evaluate':
            p.add_argument('--checkpoint',type=Path,required=True)
            p.add_argument('--partition',choices=['validation','test'],default='test')
    p = sub.add_parser('compare')
    p.add_argument('--metrics',nargs='*',type=Path,default=[])
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.operation == 'compare':
        from .experiments.compare import compare
        print(compare(root,args.metrics))
        return
    datasets = ['ciao','epinions'] if args.dataset == 'both' else [args.dataset]
    if args.operation in ['train','evaluate'] and args.dataset == 'both' and (getattr(args,'resume',None) or getattr(args,'checkpoint',None)):
        parser.error('A checkpoint belongs to one dataset; select it explicitly')
    for ds in datasets:
        if args.operation == 'audit':
            from .data.audit import audit_all, audit_dataset
            result = audit_all(root) if args.dataset == 'both' else audit_dataset(root,ds)[0]
            print(json.dumps(result))
            if args.dataset == 'both':
                break
        elif args.operation == 'prepare':
            from .data.prepare import prepare
            print(json.dumps(prepare(root,ds,args.seed)))
        elif args.operation == 'candidates':
            from .data.prepare import load_prepared
            from .evaluation.candidates import make_candidates
            data,splits,info = load_prepared(root,ds)
            for partition in ['validation','test']:
                print(json.dumps(make_candidates(root,ds,data,splits,info,partition,args.seed)),flush=True)
        elif args.operation in ['smoke','train','preflight']:
            config = yaml.safe_load((args.config or root/'configs'/f'{ds}.yaml').read_text())
            if config.get('dataset',ds) != ds:
                raise ValueError('Explicit configuration belongs to another dataset')
            config['dataset'] = ds
            if args.operation == 'smoke':
                from .experiments.smoke import smoke
                smoke(root,ds,config,args.device)
            elif args.operation=='preflight':
                from .experiments.gpu_preflight import preflight
                execution=json.loads(args.execution.read_text()) if args.execution else None
                print(preflight(root,ds,config,execution))
            else:
                from .training.runner import train
                if args.social_batch:
                    if args.run_kind != 'pilot':
                        parser.error('--social-batch override is pilot-only')
                    config['social_batch_size'] = args.social_batch
                execution=json.loads(args.execution.read_text()) if args.execution else None
                print(train(root,ds,config,args.device,args.run_kind,args.resume,args.max_steps,
                    execution,args.durable_dir,args.epochs_this_session))
        else:
            from .training.runner import evaluate_checkpoint
            execution=json.loads(args.execution.read_text()) if args.execution else None
            print(evaluate_checkpoint(root,ds,args.checkpoint,args.device,args.partition,execution))

if __name__ == '__main__':
    main()
