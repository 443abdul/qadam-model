# Cache every image/mask as a 384x384 letterboxed uint8 array (fast training on 2 CPUs).
import json, numpy as np, cv2, sys
S = 512
man = json.load(open('/home/claude/dfu/manifest_clean.json'))
def load(r):
    im = cv2.cvtColor(cv2.imread(r['img'], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if r['mask']:
        m = cv2.imread(r['mask'], cv2.IMREAD_GRAYSCALE); m = (m > 127).astype(np.uint8)
        if m.shape != im.shape[:2]: m = cv2.resize(m, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
    else: m = np.zeros(im.shape[:2], np.uint8)
    # trim zero padding so letterboxing is consistent across sources
    ys, xs = np.where(im.sum(2) > 15)
    if len(ys) and (ys.max() - ys.min() > 20) and (xs.max() - xs.min() > 20):
        im = im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = m.shape; s = S / max(h, w); nh, nw = max(1, round(h * s)), max(1, round(w * s))
    im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA); m = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST)
    I = np.zeros((S, S, 3), np.uint8); M = np.zeros((S, S), np.uint8); V = np.zeros((S, S), np.uint8)
    y0, x0 = (S - nh) // 2, (S - nw) // 2; I[y0:y0 + nh, x0:x0 + nw] = im; M[y0:y0 + nh, x0:x0 + nw] = m; V[y0:y0 + nh, x0:x0 + nw] = 1
    return I, M, V
for split in ['train']:
    rs = man[split]; om = np.lib.format.open_memmap
    X = om(f'/home/claude/dfu/cache512_{split}_X.npy', 'w+', np.uint8, (len(rs), S, S, 3)); Y = om(f'/home/claude/dfu/cache512_{split}_Y.npy', 'w+', np.uint8, (len(rs), S, S))
    for i, r in enumerate(rs):
        X[i], Y[i], _ = load(r)
        if i % 500 == 0: X.flush(); Y.flush()
    X.flush(); Y.flush()
    print(split, X.shape, 'wound pixel fraction', round(float(Y.mean()), 4))
