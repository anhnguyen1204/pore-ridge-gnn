import argparse, copy, json, os, random
import numpy as np
import torch
from torch_geometric.loader import DataLoader

from helper import (
    SourceCropPoreDataset, load_graph_by_id, load_source_stems, load_split, make_train_aug,
)
from losses import batch_total_loss, best_f1_sweep, prf_at_threshold
from architecture import RidgeGraphNet


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    # persistent_workers=True means this runs once per worker (not per epoch);
    # each worker's RNG then evolves across the whole run from this base.
    base_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(base_seed)
    random.seed(base_seed)


def evaluate(model, loader, degree_lambda, minutia_weight, device):
    """Run model over loader in eval mode. Returns (mean_loss, probs, labels),
    with each graph's two directed copies averaged into one probability per
    undirected edge (matches how the model is scored at inference)."""
    model.eval()
    loss_sum = 0.0
    all_probs, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            loss, _, _ = batch_total_loss(logits, batch, degree_lambda=degree_lambda,
                                          minutia_weight=minutia_weight, device=device)
            loss_sum += float(loss.item())
            probs = torch.sigmoid(logits).cpu().numpy()
            M = len(probs) // 2
            all_probs.append((probs[:M] + probs[M:]) / 2)
            all_labels.append(batch.y.cpu().numpy()[:M])
    mean_loss = loss_sum / max(len(loader), 1)
    return mean_loss, np.concatenate(all_probs), np.concatenate(all_labels)


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--crop-rot-max', type=float, default=45.0,
                       help='max |tilt| in degrees for the online source crop. A 320x240 window '
                            'fits inside a 640x480 source at ANY angle (its 400px diagonal < 480), '
                            'so no angle clips or pads.')
    parser.add_argument('--crop-rot-p', type=float, default=0.5,
                       help='probability a source crop is tilted. The rest are axis-aligned at '
                            'integer offsets and so pixel-exact -- no interpolation blur, matching '
                            'val/test, which are never resampled. 1.0 tilts every crop.')
    parser.add_argument('--samples-per-source', type=int, default=10,
                       help='crops drawn per source per epoch, so the epoch is 24*this (240 at '
                            'the default 10; 9 would match the old fixed 3x3 grid, 216/epoch). '
                            'Raising it does NOT add crop variety -- it only adds gradient steps '
                            'between validation passes and shifts what ReduceLROnPlateau '
                            'patience=5 means in samples. Prefer --epochs for more training.')
    parser.add_argument('--epochs', type=int, default=150,
                       help='training epochs. Every reported run (configs/sweep.toml) used 150.')
    parser.add_argument('--pretrained', action='store_true',
                       help='initialize the resnet18 backbone from ImageNet weights instead of '
                            'from scratch (conv1 is adapted to 1-channel input by averaging its '
                            'RGB filters). Off by default since it was never wired up before.')
    parser.add_argument('--feature-stride', type=int, choices=[4, 8], default=8,
                       help='backbone output stride: 8 = truncate after layer2 (128ch, 30x40 '
                            'feature map on a 320x240 image, the long-standing default); 4 = '
                            'truncate after layer1 (64ch, 60x80), i.e. half the spatial '
                            'compression, to test whether coarse stride-8 sampling along short '
                            'candidate edges is limiting dense-fingerprint performance.')
    # ── Ablation knobs ────────────────────────────────────────────────────────
    # Each of these was a hardcoded constant until the ablation table needed it.
    # Their defaults MUST reproduce the headline config, or an ablation row and
    # the "full model" row it is subtracted from stop being comparable.
    parser.add_argument('--gamma', type=float, default=5,
                       help='candidate radius in units of mean pore spacing d = sqrt(H*W/N). '
                            'Every checkpoint in runs/ was trained at 5; keep it there unless '
                            'you are deliberately sweeping the candidate set.')
    parser.add_argument('--degree-lambda', type=float, default=1e-2,
                       help='weight on the node-degree cardinality prior. 0 disables it '
                            '(the "- degree prior" ablation).')
    parser.add_argument('--no-pore-aug', action='store_true',
                       help='disable the topology-aware pore augmentation (drop_pores with '
                            'bridging, and add_pores by edge splitting). Geometric and '
                            'photometric augmentation are untouched, so this isolates the '
                            'topological part alone.')
    parser.add_argument('--no-profile-var', action='store_true',
                       help='zero the profile_var column of edge_geom instead of dropping it, '
                            'so edge_geom_dim stays 4 and the model is parameter-identical -- '
                            'the row then isolates the feature, not the capacity. Applied to '
                            'train, val AND test: an ablated feature must be absent everywhere '
                            'or the model is evaluated on an input distribution it never saw.')
    parser.add_argument('--no-drop-pores', action='store_true',
                       help='disable ONLY drop_pores (missed-detection simulation, with '
                            'bridging); add_pores stays on. --no-pore-aug turns off both, so '
                            'this row separates the two halves of the topological augmentation.')
    parser.add_argument('--no-add-pores', action='store_true',
                       help='disable ONLY add_pores (a true edge split at a jittered midpoint); '
                            'drop_pores stays on.')
    parser.add_argument('--no-coord-noise', action='store_true',
                       help='disable the Gaussian jitter on pore coordinates. Geometric flips '
                            'and photometric augmentation are untouched.')
    # ── Capacity knobs ────────────────────────────────────────────────────────
    # Hardcoded constants until the capacity sweeps needed them. As with the
    # ablation knobs, the defaults MUST reproduce the headline config.
    parser.add_argument('--k', type=int, default=24,
                       help='CNN sample points along each candidate edge. With C it sets the '
                            'edge_proj input width (k*C + edge_geom_dim). Note a feature cell is '
                            '4px at stride 4 while a typical GT edge is ~13px, so k=24 already '
                            'oversamples short edges; the long candidates at gamma=5 are what '
                            'justify it.')
    parser.add_argument('--backbone-channels', type=int, default=32,
                       help='channels C the backbone 1x1 projection emits. Sets the node feature '
                            'width (C+2) and, with k, the edge_proj input. k and C are therefore '
                            'NOT independent knobs on that layer -- they multiply.')
    parser.add_argument('--hidden', type=int, default=128,
                       help='graph-network hidden width d. Dominates parameter count '
                            'quadratically (the four edge-update MLPs alone are ~16*d^2), unlike '
                            'k and C which only scale one input projection linearly.')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--num-workers', type=int, default=16,
                       help='DataLoader workers for the online-cropping train loader. Every '
                            'reported run used 16; lower it on small machines (the smoke test '
                            'uses 2). Does not change what is sampled, only who samples it.')
    # Must stay None: the name is built below from the flags actually passed, and
    # `args.save_path or <computed>` only reaches that fallback when this is falsy.
    # A literal default here (it used to be the template string itself) is truthy,
    # so every run in a sweep wrote to one file and overwrote the previous one.
    parser.add_argument('--save-path', type=str, default=None,
                       help='defaults to runs/theta_sourcecrop[_pretrained][_stride4]_'
                            'seed{seed}.pt, so sweep runs never overwrite each other.')
    args = parser.parse_args()

    set_seed(args.seed)

    # ── Hyperparameters ───────────────────────────────────────────────────────
    _split    = load_split()
    val_ids   = _split['val_ids']
    test_ids  = _split['test_ids']          # DBI-A ids 1-30 unless the split overrides it

    epochs            = args.epochs
    lr                = 1e-3
    weight_decay      = 1e-5
    batch_size        = 5
    dropout           = 0.15
    name_suffix       = (('_pretrained' if args.pretrained else '') +
                         ('_stride4' if args.feature_stride == 4 else '') +
                         # Ablation tags: only appended when the knob is off its
                         # headline value, so the full-model filenames are unchanged
                         # and the existing runs/ checkpoints stay addressable.
                         ('_noporeaug' if args.no_pore_aug else '') +
                         ('_nodrop' if args.no_drop_pores else '') +
                         ('_noadd' if args.no_add_pores else '') +
                         ('_nonoise' if args.no_coord_noise else '') +
                         ('_noprofvar' if args.no_profile_var else '') +
                         ('_nodegprior' if args.degree_lambda == 0 else '') +
                         ('_norot' if args.crop_rot_p == 0 else '') +
                         (f'_gamma{args.gamma:g}' if args.gamma != 5 else '') +
                         # lambda=0 is already tagged _nodegprior above; only the other
                         # non-default sweep points need a tag of their own.
                         (f'_lam{args.degree_lambda:g}'
                          if args.degree_lambda not in (0.0, 1e-2) else '') +
                         (f'_k{args.k}' if args.k != 24 else '') +
                         (f'_c{args.backbone_channels}' if args.backbone_channels != 32 else '') +
                         (f'_h{args.hidden}' if args.hidden != 128 else ''))
    save_path         = (args.save_path or
                        f'runs/theta_sourcecrop{name_suffix}_seed{args.seed}.pt')
    if os.path.dirname(save_path):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

    gamma             = args.gamma
    k                 = args.k
    degree_lambda     = args.degree_lambda
    minutia_weight    = 1.0
    backbone_channels = args.backbone_channels
    hidden            = args.hidden
    use_profile_var   = not args.no_profile_var

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    gpu_name = torch.cuda.get_device_name(0) if device == 'cuda' else None
    print(f"Using device: {device}" + (f" ({gpu_name})" if gpu_name else ""))
    print(f"seed={args.seed}  pretrained={args.pretrained}  "
          f"feature_stride={args.feature_stride}  save_path={save_path}")

    # ── Augmentation ──────────────────────────────────────────────────────────
    train_aug       = make_train_aug()
    hflip_p         = 0.5
    vflip_p         = 0.5
    noise_p         = 0.0 if args.no_coord_noise else 0.5
    noise_std       = 1.0
    # --no-pore-aug is the joint switch; the two single-op flags let the table
    # separate drop+bridge from add-by-split.
    drop_pores_p    = 0.0 if (args.no_pore_aug or args.no_drop_pores) else 0.5
    drop_pores_frac = 0.05
    add_pores_p     = 0.0 if (args.no_pore_aug or args.no_add_pores) else 0.5
    add_pores_frac  = 0.05

    # ── Data loaders ──────────────────────────────────────────────────────────
    # Crop online from the 640x480 sources. Index -> source is deterministic and
    # every source is drawn samples_per_source times per epoch, so the per-source
    # balance of the fixed grid is preserved; only the windows are random.
    train_stems = load_source_stems(split='train')
    train_dataset = SourceCropPoreDataset(
        train_stems, samples_per_source=args.samples_per_source,
        gamma=gamma, k=k,
        train_aug=train_aug, crop_rot_p=args.crop_rot_p, crop_rot_max=args.crop_rot_max,
        hflip_p=hflip_p, vflip_p=vflip_p,
        noise_p=noise_p, noise_std=noise_std,
        drop_pores_p=drop_pores_p, drop_pores_frac=drop_pores_frac,
        add_pores_p=add_pores_p, add_pores_frac=add_pores_frac,
        use_profile_var=use_profile_var,
        seed=args.seed,
    )
    print(f"Train sources: {len(train_stems)} (online crops, "
          f"tilt +/-{args.crop_rot_max:g} deg @ p={args.crop_rot_p:g})")
    print(f"Training samples per epoch: {len(train_dataset)}")

    loader_gen = torch.Generator()
    loader_gen.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device == 'cuda'),
        persistent_workers=args.num_workers > 0,
        worker_init_fn=seed_worker, generator=loader_gen,
    )

    # use_profile_var must match the train loader: a feature ablated in training but
    # present at eval (or vice versa) evaluates the model off its own input distribution.
    val_graphs  = [load_graph_by_id(i, gamma=gamma, k=k, use_profile_var=use_profile_var)
                  for i in val_ids]
    test_graphs = [load_graph_by_id(i, gamma=gamma, k=k, use_profile_var=use_profile_var)
                  for i in test_ids]
    eval_kwargs = {'num_workers': 0, 'pin_memory': (device == 'cuda')}
    val_loader  = DataLoader(val_graphs,  batch_size=1, shuffle=False, **eval_kwargs)  # bs=1: clean per-graph F1
    test_loader = DataLoader(test_graphs, batch_size=1, shuffle=False, **eval_kwargs)  # bs=1: clean per-graph F1

    # ── Model ─────────────────────────────────────────────────────────────────
    edge_geom_dim = 4   # [len, sin θ, cos θ, profile_var]
    model = RidgeGraphNet(backbone_channels=backbone_channels, k=k,
                          hidden=hidden, dropout=dropout,
                          edge_geom_dim=edge_geom_dim,
                          pretrained=args.pretrained,
                          feature_stride=args.feature_stride).to(device)

    opt       = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='min', factor=0.75, patience=5, min_lr=1e-5)

    print(f"Total params: {sum(p.numel() for p in model.parameters()):,}")

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_f1        = -1.0
    best_val_loss      = float('inf')
    best_thr           = 0.5
    best_epoch         = -1
    best_state         = None
    train_loss_history = []
    val_loss_history   = []
    val_f1_history     = []

    for ep in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            opt.zero_grad()
            logits = model(batch)
            loss, _, _ = batch_total_loss(logits, batch, degree_lambda=degree_lambda,
                                          minutia_weight=minutia_weight, device=device)
            loss.backward()
            opt.step()
            train_loss_sum += float(loss.item())
        mean_train_loss = train_loss_sum / max(len(train_loader), 1)

        mean_val_loss, val_probs, val_labels = evaluate(
            model, val_loader, degree_lambda, minutia_weight, device)
        val_f1, val_thr = best_f1_sweep(val_probs, val_labels)

        train_loss_history.append(mean_train_loss)
        val_loss_history.append(mean_val_loss)
        val_f1_history.append(val_f1)
        current_lr = opt.param_groups[0]['lr']
        print(f"ep {ep:03d} | train {mean_train_loss:.4f} | val {mean_val_loss:.4f} | "
              f"F1 {val_f1:.4f}@{val_thr:.2f} | lr {current_lr:.2e}")

        if val_f1 > best_val_f1:
            best_val_f1   = val_f1
            best_val_loss = mean_val_loss
            best_thr      = val_thr
            best_epoch    = ep
            best_state    = copy.deepcopy(model.state_dict())

        scheduler.step(mean_val_loss)

    if best_state is None:
        raise RuntimeError('No best checkpoint captured.')

    # ── Test evaluation ───────────────────────────────────────────────────────
    model.load_state_dict(best_state)
    mean_test_loss, test_probs, test_labels = evaluate(
        model, test_loader, degree_lambda, minutia_weight, device)
    # Scored at best_thr (chosen on val), not a test-fitted threshold, so this is
    # an honest operating point. DR/FDR match the paper's terminology: DR = recall,
    # FDR = 1 - precision.
    test_precision, test_recall, test_f1 = prf_at_threshold(
        test_probs, test_labels, best_thr)
    test_dr, test_fdr = test_recall, 1.0 - test_precision

    torch.save({
        'state_dict':         best_state,
        'backbone':           'resnet18_half_layer2' if args.feature_stride == 8 else 'resnet18_half_layer2_dilated',
        'pretrained':         args.pretrained,
        'feature_stride':     args.feature_stride,
        'crop_mode':          'source',
        'crop_rot_max':       args.crop_rot_max,
        'crop_rot_p':         args.crop_rot_p,
        'samples_per_source': args.samples_per_source,
        'seed':               args.seed,
        # Provenance: which hardware/software produced this checkpoint. Checkpoints
        # written before these keys were added do not carry them.
        'device':             device,
        'gpu_name':           gpu_name,
        'torch_version':      torch.__version__,
        'backbone_channels':  backbone_channels,
        'k':                  k,
        # Required to rebuild the model, not merely informative: model_loader sizes
        # every layer from these. It defaulted `hidden` to 128 while train1.py
        # hardcoded the same value, so the two agreed by coincidence -- the moment
        # hidden is swept, a checkpoint that does not record it cannot be loaded.
        'hidden':             hidden,
        'edge_geom_dim':      edge_geom_dim,
        # Loss/optim hyperparameters. Recorded because they DO get swept: without them
        # two checkpoints trained at different degree_lambda are indistinguishable on
        # disk, and an ablation silently attributes the difference to whatever else
        # changed. Checkpoints written before this was added have none of these keys.
        'epochs':             epochs,
        'lr':                 lr,
        'weight_decay':       weight_decay,
        'batch_size':         batch_size,
        'dropout':            dropout,
        'gamma':              gamma,
        'degree_lambda':      degree_lambda,
        'minutia_weight':     minutia_weight,
        'drop_pores_p':       drop_pores_p,
        'add_pores_p':        add_pores_p,
        'noise_p':            noise_p,
        'use_profile_var':    use_profile_var,
        'best_epoch':         best_epoch,
        'best_val_loss':      best_val_loss,
        'best_val_f1':        best_val_f1,
        'best_thr':           best_thr,
        'test_loss':          mean_test_loss,
        'test_precision':     test_precision,
        'test_recall':        test_recall,
        'test_f1':            test_f1,
        'test_dr':            test_dr,
        'test_fdr':           test_fdr,
        'train_loss_history': train_loss_history,
        'val_loss_history':   val_loss_history,
        'val_f1_history':     val_f1_history,
    }, save_path)

    print(f"\nSaved: {save_path}  (best epoch {best_epoch})")
    print(f"Best val F1   : {best_val_f1:.4f}  @ thr {best_thr:.2f}")
    print(f"Best val loss : {best_val_loss:.4f}")
    print(f"Test loss     : {mean_test_loss:.4f}")
    print(f"Test DR/FDR/F1: {test_dr:.4f} / {test_fdr:.4f} / {test_f1:.4f}  @ thr {best_thr:.2f}")
