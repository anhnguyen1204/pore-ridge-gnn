import argparse, copy, json, os, random
import numpy as np
import torch
from torch_geometric.loader import DataLoader

from helper import (
    SourceCropPoreDataset, load_graph_by_id, load_source_stems, make_train_aug,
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
                       help='crops drawn per source per epoch, so the epoch is 24*this. The '
                            'default 9 matches the old fixed grid exactly (216/epoch). Raising it '
                            'does NOT add crop variety (even 9 x 150 epochs already draws 1350 '
                            'distinct windows per source, ~1.7%% of those available) -- it only '
                            'adds gradient steps, i.e. it trains longer with a coarser val/LR '
                            'cadence, and shifts what ReduceLROnPlateau patience=5 means in '
                            'samples. Prefer --epochs for more training unless val overhead is '
                            'the bottleneck.')
    parser.add_argument('--epochs', type=int, default=150,
                       help='training epochs (default 200). Was 150, but every theta run at 150 '
                            'peaked at epoch 137-149 with val F1 still climbing, i.e. undertrained. '
                            'Runs in runs/*_seed*.pt with 150 entries in val_f1_history predate '
                            'this change.')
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
    parser.add_argument('--seed', type=int, default=0)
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
    with open('fingerprint_tracing_split.json') as f:
        _split = json.load(f)
    val_ids   = _split['val_ids']
    test_ids  = list(range(1, 31))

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
                         ('_noprofvar' if args.no_profile_var else '') +
                         ('_nodegprior' if args.degree_lambda == 0 else '') +
                         ('_norot' if args.crop_rot_p == 0 else '') +
                         (f'_gamma{args.gamma:g}' if args.gamma != 5 else ''))
    save_path         = (args.save_path or
                        f'runs/theta_sourcecrop{name_suffix}_seed{args.seed}.pt')
    if os.path.dirname(save_path):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

    gamma             = args.gamma
    k                 = 24
    degree_lambda     = args.degree_lambda
    minutia_weight    = 1.0
    backbone_channels = 32
    use_profile_var   = not args.no_profile_var

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}" +
          (f" ({torch.cuda.get_device_name(0)})" if device == 'cuda' else ""))
    print(f"seed={args.seed}  pretrained={args.pretrained}  "
          f"feature_stride={args.feature_stride}  save_path={save_path}")

    # ── Augmentation ──────────────────────────────────────────────────────────
    train_aug       = make_train_aug()
    hflip_p         = 0.5
    vflip_p         = 0.5
    noise_p         = 0.5
    noise_std       = 1.0
    drop_pores_p    = 0.0 if args.no_pore_aug else 0.5
    drop_pores_frac = 0.05
    add_pores_p     = 0.0 if args.no_pore_aug else 0.5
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
        num_workers=16, pin_memory=(device == 'cuda'), persistent_workers=True,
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
                          hidden=128, dropout=dropout,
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
        'backbone_channels':  backbone_channels,
        'k':                  k,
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
