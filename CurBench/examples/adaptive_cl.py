import argparse
import os
import glob

from curbench.algorithms import BaseTrainer, AdaptiveCLTrainer


parser = argparse.ArgumentParser()
parser.add_argument('--data', type=str, default='cifar10')
parser.add_argument('--net', type=str, default='lenet')
parser.add_argument('--gpu', type=int, default=0)
parser.add_argument('--epochs', type=int, default=200)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--pace_p', type=float, default=0.1)
parser.add_argument('--pace_q', type=float, default=2.5)
parser.add_argument('--pace_r', type=int, default=15)
parser.add_argument('--inv', type=int, default=20)
parser.add_argument('--alpha', type=float, default=0.7)
parser.add_argument('--gamma', type=float, default=0.1)
parser.add_argument('--gamma_decay', type=float, default=None)
parser.add_argument('--bottom_gamma', type=float, default=0.1)
parser.add_argument('--teacher_dir', type=str, default=None)
args = parser.parse_args()



if __name__ == '__main__':
    pretrainer = BaseTrainer(
        data_name=args.data,
        net_name=args.net,
        gpu_index=args.gpu,
        num_epochs=args.epochs,
        random_seed=args.seed,
    )
    # if args.teacher_dir is None:
    #     pretrainer.fit()

    # Find the latest base trainer run for seed 42
    if args.teacher_dir is None:
        # Get workspace runs directory
        runs_root = os.environ.get('CURBENCH_RUNS_DIR',
                                    os.path.join(os.path.dirname(__file__), '..', '..', '..', 'runs'))
        base_pattern = os.path.join(
            runs_root,
            'base',
            f'base-{args.data.split("-")[0]}-{args.net}-{args.epochs}-42-*'
        )
        matching_dirs = sorted(glob.glob(base_pattern), reverse=True)
        if matching_dirs:
            args.teacher_dir = matching_dirs[0]
        else:
            # Fallback to workspace root
            args.teacher_dir = os.path.join(runs_root, f'base-{args.data.split("-")[0]}-{args.net}-{args.epochs}-42')

    print(f'Loading teacher from: {args.teacher_dir}')
    # pretrainer.evaluate(args.teacher_dir)
    teacher_net = pretrainer.export(args.teacher_dir)


    trainer = AdaptiveCLTrainer(
        data_name=args.data,
        net_name=args.net,
        gpu_index=args.gpu,
        num_epochs=args.epochs,
        random_seed=args.seed,
        pace_p=args.pace_p,
        pace_q=args.pace_q,
        pace_r=args.pace_r,
        inv=args.inv,
        alpha=args.alpha,
        gamma=args.gamma,
        gamma_decay=args.gamma_decay,
        bottom_gamma=args.bottom_gamma,
        pretrained_net=teacher_net,
    )
    trainer.fit()
    trainer.evaluate()
