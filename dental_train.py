"""2D VoCo pretraining on the shared case-level intraoral split."""
import argparse
import hashlib
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'baselines' / 'mae'))
from util import dental_records
from models.voco_head import VoCoHead
from optimizers.lr_scheduler import WarmupCosineSchedule


class DentalVoCoDataset(Dataset):
    def __init__(self, records, grid, canvas, crop_size, queries):
        self.records, self.grid, self.canvas, self.queries = records, grid, canvas, queries
        self.cell = canvas // grid
        self.transform = transforms.Compose([
            transforms.Resize((crop_size, crop_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([transforms.ColorJitter(0.2, 0.2, 0.2, 0.05)], p=0.5),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(record['source_image_path']) as source:
            img = source.convert('RGB')
        if record['box_original'] is not None:
            # Match compare.extraction.extract._crop_box for the same annotation.
            x1, y1, x2, y2 = (int(round(v)) for v in record['box_original'])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img.width, x2), min(img.height, y2)
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f'empty crop box for {record["source_image_path"]}')
            img = img.crop((x1, y1, x2, y2))
        img = img.resize((self.canvas, self.canvas), Image.Resampling.BILINEAR)
        bases = []
        for y in range(self.grid):
            for x in range(self.grid):
                box = (x * self.cell, y * self.cell, (x + 1) * self.cell, (y + 1) * self.cell)
                bases.append(self.transform(img.crop(box)))
        queries, labels = [], []
        for _ in range(self.queries):
            x = random.randint(0, self.canvas - self.cell)
            y = random.randint(0, self.canvas - self.cell)
            queries.append(self.transform(img.crop((x, y, x + self.cell, y + self.cell))))
            labels.append([
                max(0, min(x + self.cell, (bx + 1) * self.cell) - max(x, bx * self.cell)) *
                max(0, min(y + self.cell, (by + 1) * self.cell) - max(y, by * self.cell)) / self.cell**2
                for by in range(self.grid) for bx in range(self.grid)
            ])
        return torch.stack(queries), torch.stack(bases), torch.tensor(labels, dtype=torch.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_root', required=True)
    p.add_argument('--split_json', required=True)
    p.add_argument('--categories', default='full,tooth,sextant')
    p.add_argument('--output_dir', default='exp/voco_dental_no_odontify')
    p.add_argument('--grid', type=int, default=4)
    p.add_argument('--canvas_size', type=int, default=448)
    p.add_argument('--crop_size', type=int, default=128)
    p.add_argument('--queries', type=int, default=2)
    p.add_argument('--batch_size', type=int, default=2, help='per GPU')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--num_steps', type=int, default=100000)
    p.add_argument('--warmup_steps', type=int, default=5000)
    p.add_argument('--save_every', type=int, default=1000)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight_decay', type=float, default=0.05)
    p.add_argument('--feature_size', type=int, default=48)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--resume')
    p.add_argument('--no_amp', action='store_true')
    p.add_argument('--use_checkpoint', action='store_true')
    args = p.parse_args()
    if args.grid < 2 or args.canvas_size % args.grid or args.crop_size < 64 or args.crop_size % 32 or args.queries < 1:
        p.error('grid must be >= 2 and divide canvas_size; crop_size must be >= 64 and divisible by 32; queries must be positive')
    if args.num_steps < 1 or not 0 <= args.warmup_steps < args.num_steps or args.save_every < 1:
        p.error('require num_steps > warmup_steps >= 0 and save_every > 0')
    if args.feature_size < 12 or args.feature_size % 12 or args.batch_size < 1:
        p.error('feature_size must be a positive multiple of 12 and batch_size must be positive')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for training')
    args.split_sha256 = hashlib.sha256(Path(args.split_json).read_bytes()).hexdigest()
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    torch.cuda.set_device(local_rank)
    if world > 1:
        dist.init_process_group('nccl')
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    args.spatial_dims, args.in_channels, args.dropout_path_rate = 2, 3, 0.0
    records = dental_records.build_records(args.data_root, args.split_json, 'train',
                                           [c.strip() for c in args.categories.split(',') if c.strip()])
    if not records:
        raise ValueError('No training records found in the requested split/categories')
    dataset = DentalVoCoDataset(records, args.grid, args.canvas_size, args.crop_size, args.queries)
    sampler = DistributedSampler(dataset, shuffle=True, seed=args.seed) if world > 1 else None
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, shuffle=sampler is None,
                        num_workers=args.workers, pin_memory=True, drop_last=True)
    if len(loader) == 0:
        raise ValueError('Dataset is too small for the per-rank batch size')
    out = Path(args.output_dir)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        dental_records.write_manifest(records, out / 'train_manifest.jsonl')
        dental_records.print_audit(records, 'train')
    model = VoCoHead(args).cuda()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = WarmupCosineSchedule(optimizer, warmup_steps=args.warmup_steps, t_total=args.num_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=not args.no_amp)
    step, epoch = 0, 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location='cpu')
        saved_args = ckpt.get('args', {})
        if not isinstance(saved_args, dict):
            saved_args = vars(saved_args)
        for key in ('split_sha256', 'grid', 'canvas_size', 'crop_size', 'queries',
                    'categories', 'num_steps', 'warmup_steps'):
            if key in saved_args and saved_args[key] != getattr(args, key):
                raise ValueError(f'resume {key} mismatch: checkpoint={saved_args[key]!r}, '
                                 f'current={getattr(args, key)!r}')
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        scaler.load_state_dict(ckpt['scaler'])
        step, epoch = ckpt['step'], ckpt['epoch']
    if world > 1:
        model = DistributedDataParallel(model, device_ids=[local_rank])
    model.train()
    optimizer.zero_grad(set_to_none=True)
    while step < args.num_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for queries, bases, labels in loader:
            queries = queries.flatten(0, 1).cuda(non_blocking=True)
            bases = bases.flatten(0, 1).cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)
            with torch.cuda.amp.autocast(enabled=not args.no_amp):
                pos, neg, reg = model(queries, bases, labels)
                loss = pos + neg + reg
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1
            if rank == 0 and (step == 1 or step % 20 == 0):
                print(f'step {step}/{args.num_steps} loss={loss.item():.4f} pos={pos.item():.4f} neg={neg.item():.4f} base={reg.item():.4f}', flush=True)
            if rank == 0 and (step % args.save_every == 0 or step == args.num_steps):
                raw_model = model.module if world > 1 else model
                torch.save({'model': raw_model.state_dict(), 'optimizer': optimizer.state_dict(),
                            'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                            'step': step, 'epoch': epoch + 1, 'args': vars(args)}, out / 'checkpoint.pth')
                torch.save({'teacher': raw_model.teacher.state_dict(), 'args': vars(args),
                            'step': step}, out / 'teacher.pth')
            if step >= args.num_steps:
                break
        epoch += 1
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
