"""Run one region's compact checkpoint on prepared SeProT-Net inputs."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from model import SeProTNet

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--region', choices=['songhua', 'pearl'], required=True)
    parser.add_argument('--checkpoint', type=Path, help='Path to a trusted compact SeBS-Net checkpoint')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoint = args.checkpoint or ROOT/'checkpoints'/f'{args.region}_s2026.pt'
    if not checkpoint.is_file():
        parser.error('provide a trusted compact checkpoint with --checkpoint')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = SeProTNet(saved['config']).to(args.device).eval()
    model.load_state_dict(saved['model'], strict=True)
    keys = ['x', 'observed_mask', 'weather', 'history_calendar', 'future_calendar', 'station_index']
    pieces = []
    with np.load(args.input) as data, torch.inference_mode():
        for first in range(0, len(data['x']), 128):
            batch = {key: torch.as_tensor(data[key][first:first+128], device=args.device) for key in keys}
            pieces.append(model(batch)['prediction'].cpu().numpy())
        metadata = {key: data[key] for key in ['origin_ns', 'base_index', 'station_index'] if key in data}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as stream:
        np.savez_compressed(stream, prediction=np.concatenate(pieces), **metadata)
    print(json.dumps(dict(output=str(args.output), region=args.region, windows=sum(len(v) for v in pieces))))


if __name__ == '__main__':
    main()
