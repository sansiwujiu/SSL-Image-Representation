"""Member 2 reconstruction training and validation-only model selection."""
import copy
import csv
import json
import math
import os
from pathlib import Path
import platform
import time
import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from models.autoencoder import Autoencoder, reconstruction_loss
from models.encoder import Encoder
from models.decoder import Decoder
from utils.seed import make_generator
from utils.mask_scheduler import mask_ratio, plot_schedule
from utils.corruption import add_gaussian_noise, make_mask
from utils.dataset import (build_pretrain_loader, IndexedImageDataset, load_fashion_mnist,
                           load_split_manifest, resolve_split_path, resolve_path, PROJECT_ROOT)


def portable_path(path):
    """Serialize artifact paths relative to the project, with POSIX separators."""
    return Path(os.path.relpath(path, PROJECT_ROOT)).as_posix()


def run_pretrain(config, settings, logger):
    config = copy.deepcopy(config)
    p = config['pretrain']
    p.update(epochs=settings['epochs'], batch_size=settings['batch_size'], learning_rate=settings['lr'])
    if p['epochs'] <= 0 or p['batch_size'] <= 0 or p['learning_rate'] <= 0:
        raise ValueError('epochs, batch size and learning rate must be positive')
    if p['optimizer'].lower() != 'adam':
        raise ValueError('Only Adam is supported')
    method, seed = settings['method'], settings['seed']
    device = torch.device(settings['device'] or ('cuda' if torch.cuda.is_available() else 'cpu'))
    torch.set_num_threads(min(4, torch.get_num_threads()))
    manifest_path = resolve_split_path(config, settings['split_file'])
    manifest = load_split_manifest(manifest_path)
    if set(manifest['train_indices']) & set(manifest['validation_indices']):
        raise ValueError('Training and validation overlap')
    train = build_pretrain_loader(config, seed=seed, split_file=manifest_path)
    validation = DataLoader(IndexedImageDataset(load_fashion_mnist(config, True),
                            manifest['validation_indices']), batch_size=p['batch_size'])
    model = Autoencoder(Encoder(settings['embedding_dim']), Decoder(settings['embedding_dim'])).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=p['learning_rate'])
    ratio = p['mask']['fixed_ratio'] if method == 'masked_ae' else None
    progressive = method == 'progressive_masked_ae'
    validation_ratio = ratio
    if progressive:
        validation_ratio = p['mask']['fixed_ratio']
        p['mask']['validation_ratio'] = validation_ratio
        p['checkpoint_selection'] = 'last_epoch'
    name = f'{method}_mask{ratio}_seed{seed}' if ratio is not None else f'{method}_seed{seed}'
    output = resolve_path(config['outputs']['results_dir']) / 'pretrain' / name
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = resolve_path(config['outputs']['checkpoints_dir']) / f'{name}_encoder.pt'
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    config['seeds'] = [seed]
    train_seed = seed + 100
    validation_seed = seed + 200
    if progressive or method == 'masked_ae':
        p['mask']['train_seed'] = train_seed
        p['mask']['validation_seed'] = validation_seed
    (output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    generator = make_generator(train_seed)

    def corrupt(x, rng, current_ratio):
        if method == 'dae':
            return add_gaussian_noise(x, p['noise_std'], rng), None
        if current_ratio is not None:
            return make_mask(x, current_ratio, rng, p['mask']['patch_size'])
        return x, None

    history, best = [], float('inf')
    best_epoch = 0
    start = time.perf_counter()
    for epoch in range(p['epochs']):
        row = {'epoch': epoch + 1}
        train_ratio = ratio
        if progressive:
            train_ratio = mask_ratio(epoch, p['epochs'], p['mask'])
            row['target_mask_ratio'] = train_ratio
        for phase, loader in [('train', train), ('validation', validation)]:
            model.train(phase == 'train')
            rng = generator if phase == 'train' else make_generator(validation_seed)
            current_ratio = train_ratio if phase == 'train' else validation_ratio
            total = full = count = masked = 0
            with torch.set_grad_enabled(phase == 'train'):
                for x in loader:
                    x = x.to(device)
                    inputs, mask = corrupt(x, rng, current_ratio)
                    prediction = model(inputs)
                    loss = reconstruction_loss(prediction, x, mask)
                    if phase == 'train':
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    total += loss.item() * len(x)
                    full += (prediction - x).square().mean().item() * len(x)
                    masked += (mask.mean().item() if mask is not None else 0) * len(x)
                    count += len(x)
            row[phase + '_loss'] = total / count
            row[phase + '_full_mse'] = full / count
            row[phase + '_mask_ratio'] = masked / count
        row['elapsed_seconds'] = time.perf_counter() - start
        history.append(row)
        if not math.isfinite(row['validation_loss']):
            raise ValueError('Non-finite validation loss')
        if row['validation_loss'] < best:
            best = row['validation_loss']
            best_epoch = epoch + 1
        # M1 uses the final encoder so it completes the whole mask schedule.
        save_epoch = p['epochs'] if progressive else best_epoch
        if epoch + 1 == save_epoch:
            torch.save(dict(encoder_state_dict=model.encoder.state_dict(), decoder_state_dict=model.decoder.state_dict(),
                            method=method, seed=seed, config=config, epoch=epoch + 1, mask_ratio=ratio,
                            label_ratio=None, validation_loss=row['validation_loss'], split_file=portable_path(manifest_path)), checkpoint)
        with (output / 'history.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(row)); writer.writeheader(); writer.writerows(history)
        logger.info('%s epoch %d/%d train %.6f val %.6f elapsed %.1fs', method, epoch+1, p['epochs'], row['train_loss'], row['validation_loss'], row['elapsed_seconds'])
    state = torch.load(checkpoint, weights_only=True, map_location=device)
    state['train_seconds'] = time.perf_counter() - start
    torch.save(state, checkpoint)
    model.encoder.load_state_dict(state['encoder_state_dict'])
    model.decoder.load_state_dict(state['decoder_state_dict'])
    model.eval()
    x = next(iter(validation))[:8].to(device)
    inputs, _ = corrupt(x, make_generator(validation_seed), validation_ratio)
    with torch.no_grad():
        save_image(torch.cat([x, inputs, model(inputs)]), output / 'reconstruction.png', nrow=len(x))
    summary = dict(method=method, best_epoch=best_epoch, validation_loss=state['validation_loss'],
                   train_seconds=state['train_seconds'], device=str(device), torch_version=str(torch.__version__),
                   platform=platform.platform(), threads=torch.get_num_threads(), checkpoint=portable_path(checkpoint))
    if progressive:
        summary.update(checkpoint_epoch=state['epoch'], best_validation_loss=best,
                       mean_train_mask_ratio=sum(r['train_mask_ratio'] for r in history) / len(history))
        plot_schedule(history, output / 'mask_schedule.png')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary
