import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui';
import 'package:camera/camera.dart';
import 'package:flutter/services.dart' show rootBundle;
import '../models/vision_models.dart';

class _ConvLayerWeights {
  final List<int> wShape;
  final Float32List weights;
  final Float32List bias;
  const _ConvLayerWeights(this.wShape, this.weights, this.bias);
}

/// Real Pure-Dart CNN Engine running folded PyTorch weights exported by ml/train_courtpulse.py.
/// Executes identically across Web, Android, and iOS without native FFI fragility.
class CourtPulseCnnEngine {
  bool _loaded = false;
  bool get isLoaded => _loaded;

  Map<String, dynamic> _metrics = {};
  Map<String, dynamic> get modelMetrics => _metrics;

  final Map<String, _ConvLayerWeights> _layers = {};

  static const int inputSize = 128;
  static const int gridSize = 8;
  static const int faceSize = 32;
  static const int embedDim = 32;

  Future<void> loadModel() async {
    if (_loaded) return;
    final metaStr = await rootBundle.loadString('assets/models/courtpulse_vision.json');
    final meta = jsonDecode(metaStr) as Map<String, dynamic>;
    _metrics = Map<String, dynamic>.from(meta['metrics'] as Map? ?? {});

    final binData = await rootBundle.load('assets/models/courtpulse_vision.bin');
    final byteBuf = binData.buffer;
    final baseOffset = binData.offsetInBytes;

    for (final rawLayer in (meta['layers'] as List)) {
      final layer = rawLayer as Map<String, dynamic>;
      final name = layer['name'] as String;
      final wShape = (layer['w_shape'] as List).map((e) => (e as num).toInt()).toList();
      final wOffset = (layer['w_offset'] as num).toInt();
      final wLen = (layer['w_len'] as num).toInt();
      final bOffset = (layer['b_offset'] as num).toInt();
      final bLen = (layer['b_len'] as num).toInt();

      final w = Float32List.view(byteBuf, baseOffset + wOffset, wLen);
      final b = Float32List.view(byteBuf, baseOffset + bOffset, bLen);
      _layers[name] = _ConvLayerWeights(wShape, Float32List.fromList(w), Float32List.fromList(b));
    }
    _loaded = true;
  }

  /// Runs CourtVisionNet on normalized [3, 128, 128] CHW RGB tensor -> detected bounding boxes
  List<DetectedObject> detect(
    Float32List chwRgb128, {
    List<EnrolledPlayer> enrolledPlayers = const [],
    CourtCalibration? calibration,
    double confThreshold = 0.42,
  }) {
    if (!_loaded) return const [];

    var x = _conv2d(chwRgb128, 3, 128, 128, _layers['det_stage1']!, stride: 2, pad: 1, relu6: true);
    x = _conv2d(x, 16, 64, 64, _layers['det_stage2']!, stride: 2, pad: 1, relu6: true);
    x = _conv2d(x, 32, 32, 32, _layers['det_stage3']!, stride: 2, pad: 1, relu6: true);
    x = _conv2d(x, 48, 16, 16, _layers['det_stage4']!, stride: 2, pad: 1, relu6: true);
    x = _conv2d(x, 64, 8, 8, _layers['det_stage5']!, stride: 1, pad: 1, relu6: true);
    final out = _conv2d(x, 64, 8, 8, _layers['det_head']!, stride: 1, pad: 0, relu6: false); // [10, 8, 8]

    final rawDetections = <DetectedObject>[];
    const hw = gridSize * gridSize;

    for (int gy = 0; gy < gridSize; gy++) {
      for (int gx = 0; gx < gridSize; gx++) {
        final cellIdx = gy * gridSize + gx;
        final objProb = _sigmoid(out[0 * hw + cellIdx]);
        if (objProb < confThreshold) continue;

        final bx = (gx + _sigmoid(out[1 * hw + cellIdx])) / gridSize;
        final by = (gy + _sigmoid(out[2 * hw + cellIdx])) / gridSize;
        final bw = _sigmoid(out[3 * hw + cellIdx]).clamp(0.04, 0.95);
        final bh = _sigmoid(out[4 * hw + cellIdx]).clamp(0.04, 0.95);

        // Class softmax over 5 classes
        final logits = List<double>.generate(5, (c) => out[(5 + c) * hw + cellIdx]);
        final probs = _softmax(logits);
        int bestCls = 0;
        double bestClsProb = probs[0];
        for (int c = 1; c < 5; c++) {
          if (probs[c] > bestClsProb) {
            bestClsProb = probs[c];
            bestCls = c;
          }
        }

        final combinedProb = (objProb * 0.55 + bestClsProb * 0.45).clamp(0.0, 0.999);
        if (combinedProb < confThreshold) continue;

        final x1 = (bx - bw / 2.0).clamp(0.0, 1.0);
        final y1 = (by - bh / 2.0).clamp(0.0, 1.0);
        final x2 = (bx + bw / 2.0).clamp(0.0, 1.0);
        final y2 = (by + bh / 2.0).clamp(0.0, 1.0);
        final rect = Rect.fromLTRB(x1, y1, x2, y2);
        final label = DetectionLabel.fromIndex(bestCls);

        Offset? courtM;
        if (calibration != null) {
          courtM = calibration.projectToCourtMeters(Offset(bx, y2));
        }

        rawDetections.add(DetectedObject(
          id: '${label.name}_${gy}_$gx',
          label: label,
          probability: combinedProb,
          normalizedRect: rect,
          courtMeters: courtM,
        ));
      }
    }

    final nmsDetections = _nonMaxSuppression(rawDetections, iouThreshold: 0.45);
    if (enrolledPlayers.isEmpty) return nmsDetections;

    // 1-to-1 identity assignment across surviving face boxes so one player cannot label both sides
    final faceIndices = <int>[];
    final faceEmbeddings = <int, List<double>>{};
    for (int i = 0; i < nmsDetections.length; i++) {
      if (nmsDetections[i].label == DetectionLabel.face) {
        faceIndices.add(i);
        final faceCrop = cropAndResizeChw(
          chwRgb128,
          128,
          128,
          nmsDetections[i].normalizedRect,
          faceSize,
          faceSize,
        );
        faceEmbeddings[i] = encodeFace(faceCrop);
      }
    }

    final candidates = <_FaceMatchCandidate>[];
    for (final fi in faceIndices) {
      final emb = faceEmbeddings[fi]!;
      final faceCenterY = nmsDetections[fi].normalizedRect.center.dy;
      for (final p in enrolledPlayers) {
        if (p.embedding.length != emb.length) continue;
        double dot = 0.0;
        for (int k = 0; k < emb.length; k++) {
          dot += emb[k] * p.embedding[k];
        }
        // Threshold raised to 0.68 to prevent cross-player false positives;
        // add tiny side bonus so same-side camera geometry breaks near ties.
        final sameSide = (p.side == 'A' && faceCenterY >= 0.48) || (p.side == 'B' && faceCenterY < 0.48);
        if (dot >= 0.68) {
          candidates.add(_FaceMatchCandidate(
            faceIndex: fi,
            player: p,
            cosine: dot,
            rankScore: dot + (sameSide ? 0.08 : 0.0),
          ));
        }
      }
    }
    candidates.sort((a, b) => b.rankScore.compareTo(a.rankScore));

    final assignedFace = <int, MapEntry<String, double>>{};
    final usedNames = <String>{};
    for (final c in candidates) {
      final key = c.player.name.toLowerCase();
      if (assignedFace.containsKey(c.faceIndex) || usedNames.contains(key)) continue;
      final prob = _sigmoid((c.cosine - 0.55) * 8.0).clamp(0.05, 0.998);
      assignedFace[c.faceIndex] = MapEntry(c.player.name, prob);
      usedNames.add(key);
    }

    final finalDetections = List<DetectedObject>.from(nmsDetections);
    for (final fi in faceIndices) {
      final d = finalDetections[fi];
      final match = assignedFace[fi];
      finalDetections[fi] = DetectedObject(
        id: d.id,
        label: d.label,
        probability: d.probability,
        normalizedRect: d.normalizedRect,
        identityName: match?.key ?? 'Unknown Player',
        identityConfidence: match?.value ?? d.probability,
        courtMeters: d.courtMeters,
      );
    }
    return finalDetections;
  }

  /// Runs FaceEmbedNet on a [3, 32, 32] face crop -> 32-D L2-normalized embedding
  List<double> encodeFace(Float32List chwFace32) {
    if (!_loaded) return List<double>.filled(embedDim, 0.0);

    var x = _conv2d(chwFace32, 3, 32, 32, _layers['face_c1']!, stride: 2, pad: 1, relu6: true); // [16, 16, 16]
    x = _conv2d(x, 16, 16, 16, _layers['face_c2']!, stride: 2, pad: 1, relu6: true); // [32, 8, 8]
    x = _conv2d(x, 32, 8, 8, _layers['face_c3']!, stride: 2, pad: 1, relu6: true); // [48, 4, 4]

    // Global average pool -> 48
    final pooled = Float32List(48);
    const spatial = 16; // 4x4
    for (int c = 0; c < 48; c++) {
      double sum = 0.0;
      final base = c * spatial;
      for (int i = 0; i < spatial; i++) {
        sum += x[base + i];
      }
      pooled[c] = sum / spatial;
    }

    // Linear FC [32, 48] + bias [32]
    final fc = _layers['face_fc']!;
    final emb = List<double>.filled(embedDim, 0.0);
    double normSq = 0.0;
    for (int o = 0; o < embedDim; o++) {
      double acc = fc.bias[o];
      final wBase = o * 48;
      for (int i = 0; i < 48; i++) {
        acc += pooled[i] * fc.weights[wBase + i];
      }
      emb[o] = acc;
      normSq += acc * acc;
    }

    final norm = math.sqrt(math.max(1e-12, normSq));
    for (int o = 0; o < embedDim; o++) {
      emb[o] /= norm;
    }
    return emb;
  }

  /// Matches a live face embedding against enrolled players using cosine similarity
  MapEntry<String, double>? matchEnrolledFace(List<double> emb, List<EnrolledPlayer> players) {
    if (players.isEmpty) return null;
    EnrolledPlayer? bestPlayer;
    double bestCos = -1.0;

    for (final p in players) {
      if (p.embedding.length != emb.length) continue;
      double dot = 0.0;
      for (int i = 0; i < emb.length; i++) {
        dot += emb[i] * p.embedding[i];
      }
      if (dot > bestCos) {
        bestCos = dot;
        bestPlayer = p;
      }
    }

    if (bestPlayer == null) return null;
    if (bestCos < 0.68) return null;
    final prob = _sigmoid((bestCos - 0.55) * 8.0).clamp(0.05, 0.998);
    return MapEntry(bestPlayer.name, prob);
  }

  /// Crops a normalized Rect from a CHW tensor and bilinearly resizes to [outW x outH]
  static Float32List cropAndResizeChw(
    Float32List src,
    int srcW,
    int srcH,
    Rect normRect,
    int outW,
    int outH,
  ) {
    final out = Float32List(3 * outW * outH);
    final x0 = normRect.left * srcW;
    final y0 = normRect.top * srcH;
    final rw = math.max(1.0, normRect.width * srcW);
    final rh = math.max(1.0, normRect.height * srcH);
    final srcPlane = srcW * srcH;
    final dstPlane = outW * outH;

    for (int oy = 0; oy < outH; oy++) {
      final sy = (y0 + (oy + 0.5) * rh / outH).clamp(0.0, srcH - 1.001).floor();
      for (int ox = 0; ox < outW; ox++) {
        final sx = (x0 + (ox + 0.5) * rw / outW).clamp(0.0, srcW - 1.001).floor();
        final sIdx = sy * srcW + sx;
        final dIdx = oy * outW + ox;
        out[dIdx] = src[sIdx];
        out[dstPlane + dIdx] = src[srcPlane + sIdx];
        out[2 * dstPlane + dIdx] = src[2 * srcPlane + sIdx];
      }
    }
    return out;
  }

  /// Converts mobile CameraImage (YUV420 or BGRA8888) directly into [3, 128, 128] CHW Float32List,
  /// applying camera sensorOrientation (0, 90, 180, 270) so pixels match upright preview.
  static Float32List? chwFromCameraImage(CameraImage image, {int sensorOrientation = 0}) {
    final w = image.width;
    final h = image.height;
    if (w <= 0 || h <= 0 || image.planes.isEmpty) return null;

    final rot = ((sensorOrientation % 360) + 360) % 360;
    final out = Float32List(3 * inputSize * inputSize);
    const planeSize = inputSize * inputSize;

    int srcX(int ox, int oy) {
      switch (rot) {
        case 90:
          return (oy * w) ~/ inputSize;
        case 180:
          return ((inputSize - 1 - ox) * w) ~/ inputSize;
        case 270:
          return ((inputSize - 1 - oy) * w) ~/ inputSize;
        default:
          return (ox * w) ~/ inputSize;
      }
    }

    int srcY(int ox, int oy) {
      switch (rot) {
        case 90:
          return ((inputSize - 1 - ox) * h) ~/ inputSize;
        case 180:
          return ((inputSize - 1 - oy) * h) ~/ inputSize;
        case 270:
          return (ox * h) ~/ inputSize;
        default:
          return (oy * h) ~/ inputSize;
      }
    }

    // Single plane BGRA / RGBA (iOS, Android, or canvas buffers)
    if (image.planes.length == 1 || image.format.group == ImageFormatGroup.bgra8888) {
      final bytes = image.planes[0].bytes;
      final stride = image.planes[0].bytesPerRow;
      final bpp = image.planes[0].bytesPerPixel ?? 4;
      final isBgra = image.format.group == ImageFormatGroup.bgra8888;
      for (int oy = 0; oy < inputSize; oy++) {
        for (int ox = 0; ox < inputSize; ox++) {
          final sx = srcX(ox, oy);
          final sy = srcY(ox, oy);
          final idx = sy * stride + sx * bpp;
          if (idx + 2 < bytes.length) {
            final dIdx = oy * inputSize + ox;
            out[dIdx] = (isBgra ? bytes[idx + 2] : bytes[idx]) / 255.0; // R
            out[planeSize + dIdx] = bytes[idx + 1] / 255.0; // G
            out[2 * planeSize + dIdx] = (isBgra ? bytes[idx] : bytes[idx + 2]) / 255.0; // B
          }
        }
      }
      return out;
    }

    // 2-plane semi-planar YUV (NV12 / NV21 / iOS bi-planar YUV420)
    if (image.planes.length == 2) {
      final yPlane = image.planes[0];
      final uvPlane = image.planes[1];
      final yRowStride = yPlane.bytesPerRow;
      final uvRowStride = uvPlane.bytesPerRow;
      final uvPixelStride = uvPlane.bytesPerPixel ?? 2;
      final isNv21 = image.format.group == ImageFormatGroup.nv21;

      for (int oy = 0; oy < inputSize; oy++) {
        for (int ox = 0; ox < inputSize; ox++) {
          final sx = srcX(ox, oy);
          final sy = srcY(ox, oy);
          final yIdx = sy * yRowStride + sx;
          final uvIdx = (sy >> 1) * uvRowStride + (sx >> 1) * uvPixelStride;

          if (yIdx < yPlane.bytes.length && uvIdx + 1 < uvPlane.bytes.length) {
            final yp = yPlane.bytes[yIdx];
            final b1 = uvPlane.bytes[uvIdx] - 128;
            final b2 = uvPlane.bytes[uvIdx + 1] - 128;
            final up = isNv21 ? b2 : b1;
            final vp = isNv21 ? b1 : b2;

            final r = (yp + 1.370705 * vp).clamp(0.0, 255.0) / 255.0;
            final g = (yp - 0.337633 * up - 0.698001 * vp).clamp(0.0, 255.0) / 255.0;
            final b = (yp + 1.732446 * up).clamp(0.0, 255.0) / 255.0;

            final dIdx = oy * inputSize + ox;
            out[dIdx] = r;
            out[planeSize + dIdx] = g;
            out[2 * planeSize + dIdx] = b;
          }
        }
      }
      return out;
    }

    if (image.planes.length >= 3) {
      // YUV420 3-plane
      final yPlane = image.planes[0];
      final uPlane = image.planes[1];
      final vPlane = image.planes[2];
      final yRowStride = yPlane.bytesPerRow;
      final uRowStride = uPlane.bytesPerRow;
      final vRowStride = vPlane.bytesPerRow;
      final uPixelStride = uPlane.bytesPerPixel ?? 1;
      final vPixelStride = vPlane.bytesPerPixel ?? 1;

      for (int oy = 0; oy < inputSize; oy++) {
        for (int ox = 0; ox < inputSize; ox++) {
          final sx = srcX(ox, oy);
          final sy = srcY(ox, oy);
          final yIdx = sy * yRowStride + sx;
          final uIdx = (sy >> 1) * uRowStride + (sx >> 1) * uPixelStride;
          final vIdx = (sy >> 1) * vRowStride + (sx >> 1) * vPixelStride;
          if (yIdx < yPlane.bytes.length && uIdx < uPlane.bytes.length && vIdx < vPlane.bytes.length) {
            final yp = yPlane.bytes[yIdx];
            final up = uPlane.bytes[uIdx] - 128;
            final vp = vPlane.bytes[vIdx] - 128;

            final r = (yp + 1.370705 * vp).clamp(0.0, 255.0) / 255.0;
            final g = (yp - 0.337633 * up - 0.698001 * vp).clamp(0.0, 255.0) / 255.0;
            final b = (yp + 1.732446 * up).clamp(0.0, 255.0) / 255.0;

            final dIdx = oy * inputSize + ox;
            out[dIdx] = r;
            out[planeSize + dIdx] = g;
            out[2 * planeSize + dIdx] = b;
          }
        }
      }
      return out;
    }

    return null;
  }

  /// Converts RGBA byte buffer of size [srcW x srcH x 4] into [3, 128, 128] CHW Float32List
  static Float32List chwFromRgbaBytes(Uint8List rgba, int srcW, int srcH) {
    final out = Float32List(3 * inputSize * inputSize);
    const planeSize = inputSize * inputSize;
    for (int oy = 0; oy < inputSize; oy++) {
      final sy = (oy * srcH) ~/ inputSize;
      for (int ox = 0; ox < inputSize; ox++) {
        final sx = (ox * srcW) ~/ inputSize;
        final idx = (sy * srcW + sx) * 4;
        final dIdx = oy * inputSize + ox;
        out[dIdx] = rgba[idx] / 255.0;
        out[planeSize + dIdx] = rgba[idx + 1] / 255.0;
        out[2 * planeSize + dIdx] = rgba[idx + 2] / 255.0;
      }
    }
    return out;
  }

  Float32List _conv2d(
    Float32List input,
    int inC,
    int inH,
    int inW,
    _ConvLayerWeights layer, {
    required int stride,
    required int pad,
    required bool relu6,
  }) {
    final outC = layer.wShape[0];
    final kH = layer.wShape[2];
    final kW = layer.wShape[3];
    final outH = ((inH + 2 * pad - kH) ~/ stride) + 1;
    final outW = ((inW + 2 * pad - kW) ~/ stride) + 1;

    final out = Float32List(outC * outH * outW);
    final inPlane = inH * inW;
    final outPlane = outH * outW;
    final weights = layer.weights;
    final bias = layer.bias;
    final kArea = kH * kW;

    for (int oc = 0; oc < outC; oc++) {
      final bVal = bias[oc];
      final wOcOffset = oc * inC * kArea;
      final outOcOffset = oc * outPlane;

      for (int oy = 0; oy < outH; oy++) {
        final iyBase = oy * stride - pad;
        for (int ox = 0; ox < outW; ox++) {
          final ixBase = ox * stride - pad;
          double acc = bVal;

          for (int ic = 0; ic < inC; ic++) {
            final inIcOffset = ic * inPlane;
            final wIcOffset = wOcOffset + ic * kArea;

            for (int ky = 0; ky < kH; ky++) {
              final iy = iyBase + ky;
              if (iy < 0 || iy >= inH) continue;
              final inRowOffset = inIcOffset + iy * inW;
              final wRowOffset = wIcOffset + ky * kW;

              for (int kx = 0; kx < kW; kx++) {
                final ix = ixBase + kx;
                if (ix < 0 || ix >= inW) continue;
                acc += input[inRowOffset + ix] * weights[wRowOffset + kx];
              }
            }
          }

          if (relu6) {
            if (acc < 0.0) acc = 0.0;
            if (acc > 6.0) acc = 6.0;
          }
          out[outOcOffset + oy * outW + ox] = acc;
        }
      }
    }
    return out;
  }

  static double _sigmoid(double z) {
    if (z >= 0) {
      final ez = math.exp(-z);
      return 1.0 / (1.0 + ez);
    } else {
      final ez = math.exp(z);
      return ez / (1.0 + ez);
    }
  }

  static List<double> _softmax(List<double> logits) {
    final maxL = logits.reduce(math.max);
    final exps = logits.map((v) => math.exp(v - maxL)).toList();
    final sum = exps.reduce((a, b) => a + b);
    return exps.map((e) => e / sum).toList();
  }

  static List<DetectedObject> _nonMaxSuppression(
    List<DetectedObject> boxes, {
    double iouThreshold = 0.45,
  }) {
    final sorted = List<DetectedObject>.from(boxes)
      ..sort((a, b) => b.probability.compareTo(a.probability));
    final kept = <DetectedObject>[];

    for (final cand in sorted) {
      bool suppress = false;
      for (final k in kept) {
        if (k.label == cand.label && _iou(k.normalizedRect, cand.normalizedRect) > iouThreshold) {
          suppress = true;
          break;
        }
      }
      if (!suppress) kept.add(cand);
    }
    return kept;
  }

  static double _iou(Rect a, Rect b) {
    final inter = a.intersect(b);
    if (inter.width <= 0 || inter.height <= 0) return 0.0;
    final interArea = inter.width * inter.height;
    final unionArea = a.width * a.height + b.width * b.height - interArea;
    return unionArea <= 0 ? 0.0 : interArea / unionArea;
  }
}

class _FaceMatchCandidate {
  final int faceIndex;
  final EnrolledPlayer player;
  final double cosine;
  final double rankScore;

  const _FaceMatchCandidate({
    required this.faceIndex,
    required this.player,
    required this.cosine,
    required this.rankScore,
  });
}
