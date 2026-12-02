# Build a deduplicated manifest. FUSeg validation (200) and Medetec (160) are held out as test sets;
# any training image that is a near-duplicate of a test image (perceptual hash distance <= 6) is dropped.
import glob, os, json
from PIL import Image
import imagehash, numpy as np
B = '/home/claude/dfu'
F = B + '/ws/data/Foot Ulcer Segmentation Challenge'
M = B + '/ws/data/Medetec_foot_ulcer_224'
def pairs(img_dir, lbl_dir, src):
    out = []
    for f in sorted(glob.glob(img_dir + '/*')):
        stem = os.path.splitext(os.path.basename(f))[0]
        m = glob.glob(lbl_dir + '/' + stem + '.*')
        if m: out.append({'img': f, 'mask': m[0], 'src': src})
    return out
test_fuseg = pairs(F + '/validation/images', F + '/validation/labels', 'fuseg_val')
test_medetec = pairs(M + '/train/images', M + '/train/labels', 'medetec') + pairs(M + '/test/images', M + '/test/labels', 'medetec')
train = pairs(F + '/train/images', F + '/train/labels', 'fuseg')
train += pairs(B + '/src/azhseg/train/images', B + '/src/azhseg/train/labels', 'azh') + pairs(B + '/src/azhseg/test/images', B + '/src/azhseg/test/labels', 'azh')
train += pairs(B + '/src/wseg/wseg_dataset/sample', B + '/src/wseg/wseg_dataset/mask', 'wseg')
neg = [{'img': f, 'mask': None, 'src': 'azh_neg'} for f in sorted(glob.glob(B + '/src/azhcls/dataset/*/N/*') + glob.glob(B + '/src/azhcls/dataset/*/BG/*'))]
def h(f):
    im = Image.open(f).convert('RGB')
    a = np.array(im); ys, xs = np.where(a.sum(2) > 15)   # ignore zero padding
    if len(ys): im = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    return imagehash.phash(im, hash_size=8)
print('hashing', len(test_fuseg) + len(test_medetec) + len(train) + len(neg), flush=True)
for r in test_fuseg + test_medetec + train + neg: r['h'] = h(r['img'])
tests = test_fuseg + test_medetec
def near(r, pool): return min(r['h'] - t['h'] for t in pool) <= 6
kept, dropped = [], {}
for r in train:
    if near(r, tests): dropped[r['src']] = dropped.get(r['src'], 0) + 1; continue
    kept.append(r)
uniq, dup, hs = [], 0, []
for r in kept:
    if any(r['h'] - x <= 4 for x in hs): dup += 1; continue
    hs.append(r['h']); uniq.append(r)
rng = np.random.default_rng(7); idx = rng.permutation(len(neg)); ntest = set(idx[:len(neg) // 5].tolist())
neg_train = [n for i, n in enumerate(neg) if i not in ntest]; neg_test = [n for i, n in enumerate(neg) if i in ntest]
for r in uniq + tests + neg: r.pop('h', None)
man = {'train': uniq + neg_train, 'test_fuseg': test_fuseg, 'test_medetec': test_medetec, 'test_neg': neg_test}
json.dump(man, open(B + '/manifest.json', 'w'), indent=0)
from collections import Counter
print('dropped near-duplicates of test images:', dropped)
print('dropped duplicates within training:', dup)
print('train by source:', Counter(r['src'] for r in man['train']))
print({k: len(v) for k, v in man.items()})
