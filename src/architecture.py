import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv
from torchvision.models import resnet18, ResNet18_Weights


def bilinear_sample_fm_differentiable(fm, xs_norm, ys_norm):
    fm4     = fm.unsqueeze(0)
    grid    = torch.stack([xs_norm, ys_norm], dim=-1).view(1, 1, -1, 2)
    sampled = F.grid_sample(fm4, grid, mode='bilinear',
                            padding_mode='border', align_corners=True)
    return sampled.squeeze(0).squeeze(1).permute(1, 0)


def _dilate_layer2(layer2):
    """Convert layer2's stride-2 downsampling BasicBlock into a dilation-2
    pass-through, in place, so the stage keeps layer1's spatial resolution
    instead of halving it again -- both BasicBlocks still run, same depth,
    same param count, just no longer shrinking the map.

    torchvision's built-in replace_stride_with_dilation only works for
    Bottleneck (resnet50+): BasicBlock.conv1 hard-codes dilation=1 and its
    constructor raises NotImplementedError for dilation>1, so this patches
    the already-built conv modules' stride/dilation/padding directly instead.
    That's safe because none of those three affect a Conv2d's weight shape --
    a pretrained block's existing weights stay valid unmodified.

    Standard "replace stride with dilation" semantics: the first block loses
    its stride (dilation stays 1), and the *subsequent* block absorbs the
    receptive-field compensation via dilation=2 -- not the block whose stride
    was removed.
    """
    first, second = layer2[0], layer2[1]
    first.conv1.stride = (1, 1)
    if first.downsample is not None:
        first.downsample[0].stride = (1, 1)
    second.conv1.dilation = (2, 2)
    second.conv1.padding = (2, 2)


class FingerprintBackbone(nn.Module):
    def __init__(self, out_channels=64, pretrained=False, feature_stride=8):
        super().__init__()
        assert feature_stride in (4, 8), "feature_stride must be 4 (layer2 dilated) or 8 (layer2 strided, default)"
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        base = resnet18(weights=weights)
        if feature_stride == 4:
            _dilate_layer2(base.layer2)
        old_conv = base.conv1
        base.conv1 = nn.Conv2d(
            1, old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            # Averaging the (pretrained, when enabled) RGB filters into one
            # grayscale channel is the standard adaptation for 1-channel input.
            base.conv1.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        self.features = nn.Sequential(
            base.conv1, base.bn1, base.relu, base.maxpool,
            base.layer1, base.layer2,
        )
        self.proj = nn.Sequential(
            nn.Conv2d(128, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.proj(self.features(x))


class SimpleEdgeUpdate(nn.Module):
    """MLP edge update: [h_src || e || h_dst] → hidden with residual skip."""
    def __init__(self, hidden=128, dropout=0):
        super().__init__()
        self.lin1    = nn.Linear(hidden * 3, hidden)
        self.lin2    = nn.Linear(hidden, hidden)
        self.norm    = nn.LayerNorm(hidden)
        self.dropout = dropout

    def forward(self, h, edge_index, e):
        src, dst = edge_index
        z     = torch.cat([h[src], e, h[dst]], dim=-1)
        e_new = F.relu(self.lin1(z))
        e_new = F.dropout(e_new, p=self.dropout, training=self.training)
        e_new = self.lin2(e_new)
        return self.norm(e_new + e)


class RidgeGraphNet(nn.Module):
    def __init__(self, backbone_channels=32, k=16, hidden=128, heads=4, dropout=0, edge_geom_dim=3,
                 pretrained=False, feature_stride=8):
        super().__init__()
        self.backbone = FingerprintBackbone(out_channels=backbone_channels, pretrained=pretrained,
                                            feature_stride=feature_stride)

        # Node: backbone CNN feature + normalized coordinates
        node_in = backbone_channels + 2
        edge_in = k * backbone_channels + edge_geom_dim

        self.node_proj = nn.Linear(node_in, hidden)
        self.edge_proj = nn.Linear(edge_in, hidden)

        self.conv1 = TransformerConv(hidden, hidden // heads, heads=heads, edge_dim=hidden, dropout=dropout)
        self.conv2 = TransformerConv(hidden, hidden // heads, heads=heads, edge_dim=hidden, dropout=dropout)
        self.conv3 = TransformerConv(hidden, hidden // heads, heads=heads, edge_dim=hidden, dropout=dropout)
        self.conv4 = TransformerConv(hidden, hidden // heads, heads=heads, edge_dim=hidden, dropout=dropout)

        self.eu1 = SimpleEdgeUpdate(hidden, dropout)
        self.eu2 = SimpleEdgeUpdate(hidden, dropout)
        self.eu3 = SimpleEdgeUpdate(hidden, dropout)
        self.eu4 = SimpleEdgeUpdate(hidden, dropout)

        self.out     = nn.Linear(hidden, 1)
        self.dropout = dropout

    def _coords_to_grid(self, coords_px, H, W):
        x_norm = (coords_px[..., 0] / (W - 1)) * 2 - 1
        y_norm = (coords_px[..., 1] / (H - 1)) * 2 - 1
        return torch.stack([x_norm, y_norm], dim=-1)

    def forward(self, data):
        imgs       = data.img
        pores_px   = data.pores_xy
        sample_pts = data.edge_sample_pts
        edge_geom  = data.edge_geom
        edge_index = data.edge_index
        node_batch = data.batch

        if imgs.dim() == 3:
            imgs = imgs.unsqueeze(1)
        B, _, H, W = imgs.shape
        edge_batch = node_batch[edge_index[0]]

        fm_all = self.backbone(imgs)

        # Node features: bilinear CNN sample + normalised (x/W, y/H)
        node_fm_list = []
        for g in range(B):
            mask  = (node_batch == g)
            pts_g = pores_px[mask]
            fm_g  = fm_all[g]
            coords_norm = self._coords_to_grid(pts_g, H, W)
            sampled = bilinear_sample_fm_differentiable(fm_g, coords_norm[:, 0], coords_norm[:, 1])
            node_fm_list.append(sampled)
        node_fm = torch.cat(node_fm_list, dim=0)

        # Isotropic (rigid) normalisation: single scalar for both axes so the
        # coordinate feature preserves pixel distances/angles, matching edge_geom
        # (raw pixels) and dataset.py's node coords. Anisotropic W-1 / H-1 would
        # stretch y by 319/239 on these 320x240 images. NOTE: _coords_to_grid
        # stays anisotropic on purpose — grid_sample needs per-axis [-1,1].
        s = max(W - 1, 1)
        node_xy = torch.stack([pores_px[:, 0] / s, pores_px[:, 1] / s], dim=-1)
        h = F.relu(self.node_proj(torch.cat([node_fm, node_xy], dim=-1)))

        # Edge features: bilinear CNN samples along edge + geometric features
        edge_fm_list = []
        for g in range(B):
            mask_e  = (edge_batch == g)
            pts_e_g = sample_pts[mask_e]
            M_g     = pts_e_g.shape[0]
            fm_g    = fm_all[g]
            pts_flat    = pts_e_g.reshape(-1, 2)
            coords_norm = self._coords_to_grid(pts_flat, H, W)
            sampled_flat = bilinear_sample_fm_differentiable(
                fm_g, coords_norm[:, 0], coords_norm[:, 1])
            edge_fm_list.append(sampled_flat.reshape(M_g, -1))
        edge_fm = torch.cat(edge_fm_list, dim=0)

        e = F.relu(self.edge_proj(torch.cat([edge_fm, edge_geom], dim=-1)))

        # 4 rounds: TransformerConv (node update, residual) + SimpleEdgeUpdate (residual inside)
        h_new = F.relu(self.conv1(h, edge_index, e))
        h_new = F.dropout(h_new, p=self.dropout, training=self.training)
        h = h_new + h 
        e = self.eu1(h, edge_index, e)

        h_new = F.relu(self.conv2(h, edge_index, e))
        h_new = F.dropout(h_new, p=self.dropout, training=self.training)
        h = h + h_new
        e = self.eu2(h, edge_index, e)

        h_new = F.relu(self.conv3(h, edge_index, e))
        h_new = F.dropout(h_new, p=self.dropout, training=self.training)
        h =  h_new + h 
        e = self.eu3(h, edge_index, e)

        h_new = F.relu(self.conv4(h, edge_index, e))
        h_new = F.dropout(h_new, p=self.dropout, training=self.training)
        h = h + h_new
        e = self.eu4(h, edge_index, e)

        return self.out(e).squeeze(-1)
