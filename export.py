# Export best checkpoint to ONNX (fp32) and int8 (static QDQ, per-channel, calibrated on training images).
import sys, json, numpy as np, torch, cv2
sys.path.insert(0, '/home/claude/dfu/scripts'); import model as M
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType, QuantFormat
from onnxruntime.quantization.shape_inference import quant_pre_process
S = int(sys.argv[1]) if len(sys.argv) > 1 else 320
net = M.build(False); net.load_state_dict(torch.load('/home/claude/dfu/run/best.pt', map_location='cpu')); net.eval()
torch.onnx.export(net, torch.zeros(1, 3, S, S), '/home/claude/dfu/run/wound_fp32.onnx', input_names=['input'], output_names=['logits'], opset_version=17, dynamo=False)
quant_pre_process('/home/claude/dfu/run/wound_fp32.onnx', '/home/claude/dfu/run/wound_pre.onnx')
X = np.load('/home/claude/dfu/cache_train_X.npy', mmap_mode='r')
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255; STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
idx = np.random.default_rng(3).choice(len(X), 120, replace=False)
class R(CalibrationDataReader):
    def __init__(self): self.it = iter(idx)
    def get_next(self):
        j = next(self.it, None)
        if j is None: return None
        im = cv2.resize(np.asarray(X[j]), (S, S), interpolation=cv2.INTER_AREA)
        return {'input': ((im.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None]}
quantize_static('/home/claude/dfu/run/wound_pre.onnx', '/home/claude/dfu/run/wound_int8.onnx', R(), quant_format=QuantFormat.QDQ,
                per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
import os; print({f: round(os.path.getsize('/home/claude/dfu/run/' + f) / 1e6, 2) for f in ['wound_fp32.onnx', 'wound_int8.onnx']})
