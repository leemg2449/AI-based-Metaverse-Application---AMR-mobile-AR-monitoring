import warnings

import numpy as np
import torch
import torch.nn.functional as F

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

class FeatureModels:
    def __init__(self, device='cuda', max_kpts=2048, use_global=True, global_hw=(322, 322), retrieval='megaloc'):
        from lightglue import LightGlue, SuperPoint
        self.device = torch.device(device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable. Check GPU access or choose --device cpu.')
        self.sp = SuperPoint(max_num_keypoints=max_kpts).eval().to(self.device)
        self.lg = LightGlue(features='superpoint').eval().to(self.device)
        if retrieval not in ('megaloc', 'superpoint_pool'):
            raise ValueError(f'Unknown retrieval model: {retrieval}')
        self.retrieval = retrieval
        self.global_hw = global_hw
        self.megaloc = None
        if use_global and retrieval == 'megaloc':
            self.megaloc = torch.hub.load('gmberton/MegaLoc', 'get_trained_model', trust_repo=True)
            self.megaloc = self.megaloc.eval().to(self.device)

    def to_tensor(self, bgr):
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        return torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).float() / 255.0

    @torch.no_grad()
    def extract(self, bgr):
        return self.sp.extract(self.to_tensor(bgr), resize=None)

    @torch.no_grad()
    def global_desc(self, bgr, features=None):
        if self.retrieval == 'superpoint_pool':
            if features is None:
                features = self.extract(bgr)
            desc = features['descriptors'][0]
            xy = features['keypoints'][0]
            h, w = bgr.shape[:2]
            regions = (xy[:, 0] >= w / 2).long() + 2 * (xy[:, 1] >= h / 2).long()
            weights = F.one_hot(regions, num_classes=4).to(desc.dtype)
            pooled = torch.cat([desc.sum(dim=0, keepdim=True), weights.T @ desc])
            return F.normalize(F.normalize(pooled, dim=1).flatten(), dim=0)
        if self.megaloc is None:
            raise RuntimeError('MegaLoc was not initialized')
        x = self.to_tensor(bgr)[None]
        x = F.interpolate(x, size=self.global_hw, mode='bilinear', align_corners=False, antialias=True)
        x = (x - MEAN.to(self.device)) / STD.to(self.device)
        d = self.megaloc(x)
        d = F.normalize(d.float().reshape(1, -1), dim=1)
        return d[0]

    @torch.no_grad()
    def match(self, f0, f1):
        out = self.lg({'image0': f0, 'image1': f1})
        m = out['matches'][0]
        s = out['scores'][0]
        return m.cpu().numpy(), s.cpu().numpy()

    @torch.no_grad()
    def match_descriptors(self, f0, f1):
        query, reference = f0['descriptors'][0], f1['descriptors'][0]
        if len(query) == 0 or len(reference) < 2:
            return np.empty((0, 2), dtype=np.int64)
        sims = query @ reference.T
        scores, matches = sims.topk(2, dim=1)
        query_ids = torch.arange(len(query), device=query.device)
        best = matches[:, 0]
        mutual = sims.argmax(dim=0)[best] == query_ids
        ratio = (1.0 - scores[:, 0]) < 0.64 * (1.0 - scores[:, 1])
        good = mutual & ratio & (scores[:, 0] >= 0.70)
        return torch.stack((query_ids[good], best[good]), dim=1).cpu().numpy()

    def feats_from_numpy(self, kpts, scores, desc, wh):
        dev = self.device
        return {'keypoints': torch.from_numpy(kpts).float().to(dev)[None], 'keypoint_scores': torch.from_numpy(scores.astype(np.float32)).to(dev)[None], 'descriptors': torch.from_numpy(desc.astype(np.float32)).to(dev)[None], 'image_size': torch.tensor([wh], dtype=torch.float32, device=dev)}

def depth_at(depth_m, uv, win=1, max_rel_jump=0.05):
    H, W = depth_m.shape
    u = np.clip(np.round(uv[:, 0]).astype(int), 0, W - 1)
    v = np.clip(np.round(uv[:, 1]).astype(int), 0, H - 1)
    vals = []
    for dv in range(-win, win + 1):
        for du in range(-win, win + 1):
            vals.append(depth_m[np.clip(v + dv, 0, H - 1), np.clip(u + du, 0, W - 1)])
    V = np.stack(vals, axis=1)
    V = np.where(V > 0, V, np.nan)
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)
        med = np.nanmedian(V, axis=1)
        spread = np.nanmax(V, axis=1) - np.nanmin(V, axis=1)
    bad = ~np.isfinite(med) | (spread > max_rel_jump * med + 0.02)
    med[bad] = 0.0
    return med

def points_at_keypoints(depth_m, pixels, intrinsics, distortion, max_depth=6.0):
    import cv2

    if not len(pixels):
        return np.empty((0, 3))
    z = depth_at(depth_m, pixels)
    z[(z < 0.2) | (z > max_depth)] = np.nan
    normalized = cv2.undistortPoints(pixels.reshape(-1, 1, 2), intrinsics, distortion).reshape(-1, 2)
    return np.c_[normalized, np.ones(len(pixels))] * z[:, None]
