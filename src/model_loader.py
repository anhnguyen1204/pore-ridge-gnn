import torch


def load_checkpoint(checkpoint_path, device='cpu'):
    """
    Load a checkpoint saved by train1.py and return (model, meta).

    Returns
    -------
    model : nn.Module  (eval mode, on device)
    meta  : dict with keys: arch_label, bb_ch, k, edge_geom_dim, angle_mode,
                            best_epoch, best_val_loss, ckpt
    """
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt

    bb_ch         = ckpt.get('backbone_channels', 32) if isinstance(ckpt, dict) else 32
    k             = ckpt.get('k', 20)                 if isinstance(ckpt, dict) else 20
    edge_geom_dim = ckpt.get('edge_geom_dim', 3)      if isinstance(ckpt, dict) else 3

    if isinstance(ckpt, dict) and 'angle_mode' in ckpt:
        angle_mode = ckpt['angle_mode']
    else:
        # Checkpoints saved before angle_mode tracking was added (e.g. the
        # original best_model_v1.pt / best_model_v1_withw.pt) hardcoded one
        # encoding in dataset.py at train time. '2theta' matches the code as
        # it stood right before this field was introduced, but does NOT hold
        # for best_model_v1_withw.pt, which was trained under plain theta —
        # override double_angle manually for that checkpoint specifically.
        angle_mode = '2theta'
        print(f"WARNING: '{checkpoint_path}' has no saved angle_mode; "
              f"defaulting to '{angle_mode}'. Verify this matches how it was "
              f"trained (best_model_v1_withw.pt was actually trained on 'theta').")

    if 'eu1.lin1.weight' not in state_dict:
        raise ValueError(
            f"Cannot detect SimpleEdgeUpdate architecture in checkpoint.\n"
            f"Got keys: {[k for k in state_dict if k.startswith('eu1')][:5]}"
        )

    from architecture import RidgeGraphNet
    model = RidgeGraphNet(backbone_channels=bb_ch, k=k, hidden=128, dropout=0,
                          edge_geom_dim=edge_geom_dim)
    arch_label = 'SimpleEdgeUpdate (MLP only)'

    model.load_state_dict(state_dict)
    model.eval()
    model = model.to(device)

    meta = dict(
        arch_label           = arch_label,
        bb_ch                = bb_ch,
        k                    = k,
        edge_geom_dim        = edge_geom_dim,
        angle_mode           = angle_mode,
        best_epoch           = ckpt.get('best_epoch')   if isinstance(ckpt, dict) else None,
        best_val_loss        = ckpt.get('best_val_loss') if isinstance(ckpt, dict) else None,
        ckpt                 = ckpt,
    )
    return model, meta
