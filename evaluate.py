# Held-out evaluation. FUSeg validation = the pass/fail bar; Medetec = external site; AZH healthy skin = false positives.
import json, sys, numpy as np, cv2, torch
sys.path.insert(0, '/home/claude/dfu/scripts'); import model as M
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255; STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
def letterbox(im, S):
    ys, xs = np.where(im.sum(2) > 15); box = (0, im.shape[0], 0, im.shape[1])
    if len(ys) and (ys.max() - ys.min() > 20) and (xs.max() - xs.min() > 20): box = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)
    c = im[box[0]:box[1], box[2]:box[3]]; h, w = c.shape[:2]; s = S / max(h, w); nh, nw = max(1, round(h * s)), max(1, round(w * s))
    I = np.zeros((S, S, 3), np.uint8); y0, x0 = (S - nh) // 2, (S - nw) // 2; I[y0:y0 + nh, x0:x0 + nw] = cv2.resize(c, (nw, nh), interpolation=cv2.INTER_AREA)
    return I, (box, y0, x0, nh, nw)
def unbox(p, meta, shape):
    box, y0, x0, nh, nw = meta; out = np.zeros(shape[:2], np.float32)
    out[box[0]:box[1], box[2]:box[3]] = cv2.resize(p[y0:y0 + nh, x0:x0 + nw], (box[3] - box[2], box[1] - box[0]), interpolation=cv2.INTER_LINEAR)
    return out
def predict(net, im, S, onnx=None):
    I, meta = letterbox(im, S); x = ((I.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None]
    if onnx is not None: logit = onnx.run(None, {'input': x})[0][0, 0]
    else:
        with torch.no_grad(): logit = net(torch.from_numpy(x))[0, 0].numpy()
    return unbox(1 / (1 + np.exp(-logit)), meta, im.shape)
def run(net, S, onnx=None, thr=.5):
    man = json.load(open('/home/claude/dfu/manifest_clean.json')); res = {}
    for split in ['test_fuseg', 'test_medetec']:
        I = P = G = 0; per = []
        for r in man[split]:
            im = cv2.cvtColor(cv2.imread(r['img']), cv2.COLOR_BGR2RGB); g = cv2.imread(r['mask'], cv2.IMREAD_GRAYSCALE); g = g > (127 if g.max() > 1 else 0)
            if g.shape != im.shape[:2]: g = cv2.resize(g.astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            p = predict(net, im, S, onnx) > thr; i = (p & g).sum(); I += i; P += p.sum(); G += g.sum()
            per.append(1.0 if (p.sum() + g.sum()) == 0 else 2 * i / (p.sum() + g.sum()))
        res[split] = {'n': len(per), 'dice_dataset': round(2 * I / (P + G), 4), 'dice_mean_per_image': round(float(np.mean(per)), 4),
                      'precision': round(I / max(P, 1), 4), 'recall': round(I / max(G, 1), 4), 'iou_dataset': round(I / (P + G - I), 4)}
    fp = []
    for r in man['test_neg']:
        im = cv2.cvtColor(cv2.imread(r['img']), cv2.COLOR_BGR2RGB); fp.append(float((predict(net, im, S, onnx) > thr).mean()))
    res['test_neg'] = {'n': len(fp), 'images_with_any_wound_over_1pct': int(sum(f > .01 for f in fp)), 'mean_false_area_pct': round(100 * float(np.mean(fp)), 3)}
    return res
if __name__ == '__main__':
    torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 2)
    ck, S = sys.argv[1], int(sys.argv[2])
    if ck.endswith('.onnx'):
        import onnxruntime as ort; so = ort.SessionOptions(); so.intra_op_num_threads = 1
        sess = ort.InferenceSession(ck, so); print(json.dumps(run(None, S, sess), indent=1))
    else:
        net = M.build(False); net.load_state_dict(torch.load(ck, map_location='cpu')); net.eval(); print(json.dumps(run(net, S), indent=1))
