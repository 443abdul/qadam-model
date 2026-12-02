# ORB feature matching: flag any training patch that shares many matching keypoints with a held-out test image.
import json, cv2, numpy as np, sys
from multiprocessing import Pool
man = json.load(open('/home/claude/dfu/manifest.json'))
orb = cv2.ORB_create(nfeatures=400)
def feat(f, size):
    im = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    if im is None: return None
    s = size / max(im.shape); im = cv2.resize(im, None, fx=s, fy=s) if s < 1 else im
    k, d = orb.detectAndCompute(im, None); return d
tests = man['test_fuseg'] + man['test_medetec']
TD = [feat(t['img'], 512) for t in tests]
bf = cv2.BFMatcher(cv2.NORM_HAMMING)
def check(r):
    d = feat(r['img'], 512)
    if d is None or len(d) < 20: return None
    best, who = 0, None
    for t, td in zip(tests, TD):
        if td is None or len(td) < 20: continue
        m = bf.knnMatch(d, td, k=2)
        good = sum(1 for p in m if len(p) == 2 and p[0].distance < 0.7 * p[1].distance and p[0].distance < 40)
        if good > best: best, who = good, t['img']
    return (r['img'], best, who)
if __name__ == '__main__':
    src = sys.argv[1]
    pool = [r for r in man['train'] if r['src'] == src]
    with Pool(2) as p: res = [x for x in p.map(check, pool, chunksize=20) if x]
    res.sort(key=lambda x: -x[1])
    print(src, 'checked', len(res)); print('top matches:'); [print(' ', x[1], x[0].split('/')[-1], '->', x[2].split('/')[-1]) for x in res[:12]]
    json.dump(res, open(f'/home/claude/dfu/leak_{src}.json', 'w'))
