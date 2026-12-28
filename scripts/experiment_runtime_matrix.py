"""Run paired synthetic DAG and real loopback HTTP SSE benchmarks without model APIs."""
import argparse
import asyncio
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


async def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    if args.suite in ('dag', 'all'):
        from scripts.benchmarks.dag_matrix import run_matrix, SHAPES, DISTRIBUTIONS
        await run_matrix(args.output / 'dag', shapes=('chain', 'layered') if args.smoke else SHAPES,
            distributions=('uniform',) if args.smoke else DISTRIBUTIONS,
            concurrency=(1, 2) if args.smoke else (1, 2, 4, 8), repeats=1 if args.smoke else args.dag_repeats)
    if args.suite in ('sse', 'all'):
        from scripts.benchmarks.http_sse import run_matrix
        await run_matrix(args.output / 'sse', clients=(2,) if args.smoke else (1, 8, 32),
            repeats=1 if args.smoke else args.sse_repeats, idle_seconds=.2 if args.smoke else 2.,
            events=12 if args.smoke else 120)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--suite', choices=['dag', 'sse', 'all'], default='all')
    parser.add_argument('--dag-repeats', type=int, default=10)
    parser.add_argument('--sse-repeats', type=int, default=5)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if min(args.dag_repeats, args.sse_repeats) < 1:
        parser.error('repeats must be positive')
    asyncio.run(main(args))
