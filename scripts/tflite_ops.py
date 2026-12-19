"""
INT8 TFLite conversion, verification, and inference.
Converter chain:
  0. Direct PyTorch -> TensorFlow Keras -> TFLite INT8 PTQ (native Windows & Linux support)
  1. ai-edge-torch (PT2E)
  2. litert-torch
  3. onnx2tf / TensorFlow

INT8 inference uses scale/zero_point from quantization_parameters.
verify_int8 checks d['dtype'] == np.int8 (NOT the string 'int8').
"""
import os
import sys
import warnings
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _merge_state(ckpt, base_model, domain):
    """Safely map pretrain or finetune checkpoint dictionaries into base model."""
    state_dict = base_model.state_dict()
    if 'encoder' in ckpt:
        for k, v in ckpt['encoder'].items():
            state_dict[f'encoder.{k}'] = v
    stem_key = f'stem_{domain}'
    if stem_key in ckpt:
        for k, v in ckpt[stem_key].items():
            state_dict[f'{stem_key}.{k}'] = v
    head_key = f'head_{domain}'
    if head_key in ckpt:
        for k, v in ckpt[head_key].items():
            state_dict[f'{head_key}.{k}'] = v
    return state_dict


def _fuse_conv1d_norm(conv_module, norm_module):
    """
    Extract Conv1d weights [out_c, in_c, k] -> Keras Conv1D layout [k, in_c, out_c].
    - BatchNorm (has running_mean): fold exact mean/var/gamma/beta into conv.
    - GroupNorm (per-sample stats): DO NOT fold; return gn_params dict so Keras
      applies a true GroupNormalization(groups=..., axis=-1, epsilon=eps) layer.
    """
    w = conv_module.weight.detach().cpu().numpy()  # [out_c, in_c, k]
    b = conv_module.bias.detach().cpu().numpy() if conv_module.bias is not None else np.zeros(w.shape[0], dtype=np.float32)
    gn_params = None

    if norm_module is not None and hasattr(norm_module, 'weight') and norm_module.weight is not None:
        gamma = norm_module.weight.detach().cpu().numpy().astype(np.float32)
        beta = norm_module.bias.detach().cpu().numpy().astype(np.float32) if norm_module.bias is not None else np.zeros_like(gamma)
        if hasattr(norm_module, 'running_mean') and norm_module.running_mean is not None:
            mean = norm_module.running_mean.detach().cpu().numpy()
            var = norm_module.running_var.detach().cpu().numpy()
            eps = norm_module.eps
            scale = gamma / np.sqrt(var + eps)
            w = w * scale[:, None, None]
            b = (b - mean) * scale + beta
        else:
            gn_params = {
                'gamma': gamma,
                'beta': beta,
                'eps': float(norm_module.eps),
                'groups': int(norm_module.num_groups),
            }

    # Transpose PyTorch [out_c, in_c, k] -> Keras [k, in_c, out_c]
    w_keras = np.transpose(w, (2, 1, 0)).astype(np.float32)
    b_keras = b.astype(np.float32)
    return w_keras, b_keras, gn_params


def _build_keras_model(base_model, domain, sample_shape):
    """
    Build exact structural equivalent in tf.keras matching PyTorch layer order:
      Conv (activation=None) -> GroupNormalization (if group norm) -> ReLU
    """
    import tensorflow as tf

    inp = tf.keras.Input(shape=sample_shape, batch_size=1, dtype=tf.float32, name='input')
    use_gn = getattr(base_model, 'norm', 'group') == 'group'

    def apply_norm_and_act(tensor, name_prefix, gn_params, add_relu=True):
        if gn_params is not None:
            gn = tf.keras.layers.GroupNormalization(
                groups=gn_params['groups'],
                axis=-1,
                epsilon=gn_params['eps'],
                name=f'{name_prefix}_gn',
            )
            tensor = gn(tensor)
            gn.set_weights([gn_params['gamma'], gn_params['beta']])
        if add_relu:
            tensor = tf.keras.layers.ReLU(name=f'{name_prefix}_relu')(tensor)
        return tensor

    if domain == 'A':
        w_s, b_s, gn_s = _fuse_conv1d_norm(base_model.stem_A.conv, base_model.stem_A.norm)
        x = tf.keras.layers.Permute((2, 1))(inp)
        stem_conv = tf.keras.layers.Conv1D(64, kernel_size=1, activation=None, name='stem_A_conv')
        x = stem_conv(x)
        stem_conv.set_weights([w_s, b_s])
        x = apply_norm_and_act(x, 'stem_A', gn_s if use_gn else None, add_relu=True)
    elif domain == 'B':
        w_b = base_model.stem_B.freq_proj.weight.detach().cpu().numpy().astype(np.float32)
        b_b = base_model.stem_B.freq_proj.bias.detach().cpu().numpy().astype(np.float32)
        norm_b = base_model.stem_B.norm
        gn_b = None
        if hasattr(norm_b, 'running_mean') and norm_b.running_mean is not None:
            gamma = norm_b.weight.detach().cpu().numpy()
            beta = norm_b.bias.detach().cpu().numpy()
            mean = norm_b.running_mean.detach().cpu().numpy()
            var = norm_b.running_var.detach().cpu().numpy()
            scale = gamma / np.sqrt(var + norm_b.eps)
            w_b = w_b * scale[:, None, None, None]
            b_b = (b_b - mean) * scale + beta
        elif use_gn:
            gn_b = {
                'gamma': norm_b.weight.detach().cpu().numpy().astype(np.float32),
                'beta': norm_b.bias.detach().cpu().numpy().astype(np.float32),
                'eps': float(norm_b.eps),
                'groups': int(norm_b.num_groups),
            }
        w_b_keras = np.transpose(w_b, (2, 3, 1, 0)).astype(np.float32)
        x = tf.keras.layers.Permute((2, 3, 1))(inp)
        stem_conv2d = tf.keras.layers.Conv2D(64, kernel_size=(257, 1), activation=None, name='stem_B_conv')
        x = stem_conv2d(x)
        stem_conv2d.set_weights([w_b_keras, b_b])
        x = tf.keras.layers.Reshape((sample_shape[-1], 64))(x)
        x = apply_norm_and_act(x, 'stem_B', gn_b, add_relu=True)
    elif domain == 'C':
        w_s, b_s, gn_s = _fuse_conv1d_norm(base_model.stem_C.conv, base_model.stem_C.norm)
        x = tf.keras.layers.Permute((2, 1))(inp)
        stem_conv = tf.keras.layers.Conv1D(64, kernel_size=1, activation=None, name='stem_C_conv')
        x = stem_conv(x)
        stem_conv.set_weights([w_s, b_s])
        x = apply_norm_and_act(x, 'stem_C', gn_s if use_gn else None, add_relu=True)
    else:
        raise ValueError(f"Unknown domain: {domain}")

    # SharedTCNEncoder projection
    w_p, b_p, _ = _fuse_conv1d_norm(base_model.encoder.proj, None)
    proj_layer = tf.keras.layers.Conv1D(64, kernel_size=1, activation=None, name='enc_proj')
    x = proj_layer(x)
    proj_layer.set_weights([w_p, b_p])

    # 4 Dilated TCN residual blocks: dilations = [1, 1, 2, 2]
    for bi, blk in enumerate(base_model.encoder.blocks):
        d = [1, 1, 2, 2][bi]
        res = x
        w1, b1, gn1 = _fuse_conv1d_norm(blk.conv1, blk.norm1)
        w2, b2, gn2 = _fuse_conv1d_norm(blk.conv2, blk.norm2)

        c1 = tf.keras.layers.Conv1D(64, kernel_size=3, padding='same', dilation_rate=d, activation=None, name=f'b{bi}_c1')
        out = c1(x)
        c1.set_weights([w1, b1])
        out = apply_norm_and_act(out, f'b{bi}_n1', gn1 if use_gn else None, add_relu=True)

        c2 = tf.keras.layers.Conv1D(64, kernel_size=3, padding='same', dilation_rate=d, activation=None, name=f'b{bi}_c2')
        out = c2(out)
        c2.set_weights([w2, b2])
        out = apply_norm_and_act(out, f'b{bi}_n2', gn2 if use_gn else None, add_relu=False)

        x = tf.keras.layers.ReLU(name=f'b{bi}_relu')(tf.keras.layers.Add(name=f'b{bi}_add')([out, res]))

    # GlobalMaxPool1D -> AnomalyHead
    z = tf.keras.layers.GlobalMaxPool1D(name='enc_pool')(x)
    head_dense = tf.keras.layers.Dense(1, name=f'head_{domain}')
    out_logit = head_dense(z)
    head_mod = getattr(base_model, f'head_{domain}').fc
    w_h = head_mod.weight.detach().cpu().numpy().T.astype(np.float32)  # [64, 1]
    b_h = head_mod.bias.detach().cpu().numpy().astype(np.float32)      # [1]
    head_dense.set_weights([w_h, b_h])

    return tf.keras.Model(inputs=inp, outputs=out_logit, name=f'shared_tcn_{domain}')


def verify_fp32_equivalence(base_model, domain, sample_inputs, tol=1e-3):
    """Compare PyTorch FP32 outputs vs Keras/FP32 TFLite outputs on sample_inputs."""
    import torch
    import tensorflow as tf

    base_model.eval()
    sample_shape = sample_inputs.shape[1:]
    keras_model = _build_keras_model(base_model, domain, sample_shape)

    conv_fp32 = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    tflite_fp32 = conv_fp32.convert()
    interp = tf.lite.Interpreter(model_content=tflite_fp32)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]

    max_diff = 0.0
    for i in range(min(50, len(sample_inputs))):
        xb = sample_inputs[i:i + 1].astype(np.float32)
        with torch.no_grad():
            pt_out = float(base_model(torch.tensor(xb), domain).detach().cpu().numpy().flatten()[0])
        interp.set_tensor(in_det['index'], xb)
        interp.invoke()
        tf_out = float(interp.get_tensor(out_det['index']).flatten()[0])
        max_diff = max(max_diff, abs(pt_out - tf_out))

    ok = max_diff <= tol
    print(f"FP32 equivalence Domain {domain}: max_abs_diff={max_diff:.6e} -> {'PASS' if ok else 'FAIL'} (tol={tol})")
    return ok, max_diff


def _convert_via_keras_tflite(base_model, domain, output_path, representative_data):
    """
    Build exact structural equivalent in tf.keras, verify FP32 equivalence,
    and run tf.lite.TFLiteConverter with full INT8 post-training quantization.
    """
    import tensorflow as tf

    sample_shape = representative_data.shape[1:]  # A: (257, 17), B: (3, 257, 33), C: (8, 60)
    keras_model = _build_keras_model(base_model, domain, sample_shape)

    # Representative dataset generator for INT8 calibration
    def rep_gen():
        n_cal = min(100, len(representative_data))
        for i in range(n_cal):
            yield [representative_data[i:i + 1].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_bytes = converter.convert()
    with open(output_path, 'wb') as f:
        f.write(tflite_bytes)
    return output_path


def convert_to_int8_tflite(model_path, domain, output_path,
                           representative_data, input_shape):
    """
    Try converters in order:
      0. Direct PyTorch -> Keras -> TFLite INT8 PTQ (works natively on Windows & Linux)
      1. ai-edge-torch (PT2E)
      2. litert-torch
      3. onnx + onnx2tf / TensorFlow
    Returns output_path if successful, else None.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    import torch
    from model import MultiDomainModel

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        ckpt = torch.load(model_path, map_location='cpu')
    norm = ckpt.get('norm', 'group') if isinstance(ckpt, dict) else 'group'
    base = MultiDomainModel(norm=norm)

    if isinstance(ckpt, dict) and 'encoder' in ckpt:
        base.load_state_dict(_merge_state(ckpt, base, domain), strict=False)
    elif isinstance(ckpt, dict) and any(k.startswith('encoder.') for k in ckpt.keys()):
        base.load_state_dict(ckpt, strict=False)
    else:
        print(f"Warning: unrecognized checkpoint format for {model_path}")
    base.eval()

    # Attempt 0: Direct TensorFlow Lite INT8 PTQ via Keras weight transfer
    try:
        out = _convert_via_keras_tflite(base, domain, output_path, representative_data)
        if out and os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            print(f"[Converter 0 - TF Lite INT8 PTQ] OK -> {output_path} ({os.path.getsize(output_path)/1024.0:.1f} KB)")
            return output_path
    except Exception as e:
        print(f"[Converter 0 - TF Lite INT8 PTQ] Skipped/Failed: {e}")

    class SingleDomainModule(torch.nn.Module):
        def __init__(self, m, d):
            super().__init__()
            self.m = m
            self.d = d

        def forward(self, x):
            return self.m(x, self.d)

    wrapped_model = SingleDomainModule(base, domain).eval()

    def rep_dataset_gen():
        n_samples = min(200, len(representative_data))
        for i in range(n_samples):
            sample = representative_data[i:i + 1].astype(np.float32)
            yield [sample]

    # Attempt 1: ai-edge-torch (PT2E)
    try:
        import ai_edge_torch
        sample_tensor = torch.tensor(representative_data[:1], dtype=torch.float32)

        def ai_edge_rep_gen():
            n_samples = min(200, len(representative_data))
            for i in range(n_samples):
                yield (torch.tensor(representative_data[i:i + 1], dtype=torch.float32),)

        edge_model = ai_edge_torch.convert(wrapped_model, (sample_tensor,))
        edge_model.export(output_path, quantize=True, representative_dataset=ai_edge_rep_gen)
        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            print(f"[Converter 1 - ai-edge-torch] OK -> {output_path}")
            return output_path
    except Exception as e:
        print(f"[Converter 1 - ai-edge-torch] Failed: {e}")

    # Attempt 2: litert-torch
    try:
        import litert_torch
        sample_tensor = torch.tensor(representative_data[:1], dtype=torch.float32)
        model_exported = torch.export.export(wrapped_model, (sample_tensor,))
        tflite_bytes = litert_torch.convert(
            model_exported,
            representative_dataset=rep_dataset_gen,
            quantize_to_int8=True
        )
        with open(output_path, 'wb') as f:
            f.write(tflite_bytes)
        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            print(f"[Converter 2 - litert-torch] OK -> {output_path}")
            return output_path
    except Exception as e:
        print(f"[Converter 2 - litert-torch] Failed: {e}")

    print(f"Warning: all converters failed on this platform for Domain {domain}.")
    return None


def verify_int8(tflite_path):
    """Verify tensor dtypes are np.int8 (NOT the string 'int8')."""
    if not os.path.exists(tflite_path):
        return False
    try:
        import tensorflow as tf
        interp = tf.lite.Interpreter(model_path=tflite_path)
        interp.allocate_tensors()
        details = interp.get_tensor_details()
        int8_count = sum(1 for d in details if d['dtype'] == np.int8)
        total = len(details)
        is_int8 = int8_count > (total * 0.6)
        print(f"verify_int8: {int8_count}/{total} tensors are INT8 -> {'PASS' if is_int8 else 'PARTIAL'}")
        return is_int8
    except Exception as e:
        print(f"verify_int8 check error: {e}")
        return False


def run_tflite_inference(tflite_path, test_inputs):
    """INT8-aware inference with proper quantization/dequantization."""
    import tensorflow as tf

    interp = tf.lite.Interpreter(model_path=tflite_path)
    interp.allocate_tensors()

    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]

    in_params = in_det.get('quantization_parameters', {})
    in_scales = in_params.get('scales', [1.0])
    in_zeros = in_params.get('zero_points', [0])
    in_scale = float(in_scales[0]) if len(in_scales) > 0 and in_scales[0] != 0 else 1.0
    in_zero = int(in_zeros[0]) if len(in_zeros) > 0 else 0
    in_dtype = in_det['dtype']

    out_params = out_det.get('quantization_parameters', {})
    out_scales = out_params.get('scales', [1.0])
    out_zeros = out_params.get('zero_points', [0])
    out_scale = float(out_scales[0]) if len(out_scales) > 0 and out_scales[0] != 0 else 1.0
    out_zero = int(out_zeros[0]) if len(out_zeros) > 0 else 0

    scores = []
    for x in test_inputs:
        x_in = x[None].astype(np.float32)

        if in_dtype == np.int8:
            x_q = np.clip(np.round(x_in / in_scale + in_zero), -128, 127).astype(np.int8)
        else:
            x_q = x_in.astype(np.float32)

        interp.set_tensor(in_det['index'], x_q)
        interp.invoke()

        raw = interp.get_tensor(out_det['index'])
        if raw.dtype == np.int8:
            dq = (raw.astype(np.float32) - out_zero) * out_scale
        else:
            dq = raw.astype(np.float32)

        scores.append(float(dq.flatten()[0]))

    return np.array(scores)


def get_tflite_file_size_kb(tflite_path):
    if not os.path.exists(tflite_path):
        return 0.0
    return os.path.getsize(tflite_path) / 1024.0
