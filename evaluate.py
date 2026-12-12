"""Evaluate a saved actor-critic checkpoint using its recorded configuration."""
import argparse
import json
from pathlib import Path

import torch

from oh_my_monsters.evaluation import evaluate
from oh_my_monsters.game import Game
from oh_my_monsters.model import Net


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Directory containing config.json and model.pt')
    parser.add_argument('--games', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=900000001)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.games < 1:
        parser.error('--games must be positive')
    torch.set_num_threads(1)
    config = json.loads((args.run / 'config.json').read_text())
    env = Game(config['config'], config['deck'])
    device = torch.device(args.device)
    model = Net(len(env.reset(0))).to(device)
    model.load_state_dict(torch.load(args.run / 'model.pt', map_location=device, weights_only=True))
    result = evaluate(model, config['config'], config['deck'], device, args.games, args.seed)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
