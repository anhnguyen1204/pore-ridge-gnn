import torch


def load_checkpoint(checkpoint_path, device='cpu'):
    """
    Load a checkpoint saved by train1.py and return (model, meta).

    Returns
    -------
    model : nn.Module  (eval mode, on device)
    meta  : dict with keys: arch_label, bb_ch, k, edge_geom_dim,
                            best_epoch, best_val_loss, ckpt
    """
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt

    bb_ch          = ckpt.get('backbone_channels', 32) if isinstance(ckpt, dict) else 32
    k              = ckpt.get('k', 20)                 if isinstance(ckpt, dict) else 20
    edge_geom_dim  = ckpt.get('edge_geom_dim', 3)      if isinstance(ckpt, dict) else 3
    # Checkpoints saved before the stride-4 option was added trained the stride-8
    # backbone (through layer2), so default to 8 for anything that predates this key.
    feature_stride = ckpt.get('feature_stride', 8)     if isinstance(ckpt, dict) else 8

    if 'eu1.lin1.weight' not in state_dict:
        raise ValueError(
            f"Cannot detect SimpleEdgeUpdate architecture in checkpoint.\n"
            f"Got keys: {[k for k in state_dict if k.startswith('eu1')][:5]}"
        )

    from architecture import RidgeGraphNet
    model = RidgeGraphNet(backbone_channels=bb_ch, k=k, hidden=128, dropout=0,
                          edge_geom_dim=edge_geom_dim, feature_stride=feature_stride)
    arch_label = 'SimpleEdgeUpdate (MLP only)'

    model.load_state_dict(state_dict)
    model.eval()
    model = model.to(device)

    meta = dict(
        arch_label           = arch_label,
        bb_ch                = bb_ch,
        k                    = k,
        edge_geom_dim        = edge_geom_dim,
        feature_stride       = feature_stride,
        best_epoch           = ckpt.get('best_epoch')   if isinstance(ckpt, dict) else None,
        best_val_loss        = ckpt.get('best_val_loss') if isinstance(ckpt, dict) else None,
        ckpt                 = ckpt,
    )
    return model, meta
