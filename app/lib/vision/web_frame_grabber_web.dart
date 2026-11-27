import 'dart:js_interop';
import 'dart:typed_data';
import 'package:web/web.dart' as web;
import 'courtpulse_cnn_engine.dart';

web.HTMLCanvasElement? _offscreenCanvas;
web.BroadcastChannel? _tvChannel;

web.HTMLVideoElement? _findVideo() {
  final direct = web.document.querySelector('video') as web.HTMLVideoElement?;
  if (direct != null && direct.videoWidth > 0 && direct.videoHeight > 0) return direct;

  final all = web.document.querySelectorAll('*');
  for (int i = 0; i < all.length; i++) {
    final item = all.item(i);
    if (item != null && item.isA<web.Element>()) {
      final el = item as web.Element;
      if (el.shadowRoot != null) {
        final v = el.shadowRoot!.querySelector('video') as web.HTMLVideoElement?;
        if (v != null && v.videoWidth > 0 && v.videoHeight > 0) return v;
      }
    }
  }

  if (direct != null) return direct;
  for (int i = 0; i < all.length; i++) {
    final item = all.item(i);
    if (item != null && item.isA<web.Element>()) {
      final el = item as web.Element;
      if (el.shadowRoot != null) {
        final v = el.shadowRoot!.querySelector('video') as web.HTMLVideoElement?;
        if (v != null) return v;
      }
    }
  }
  return null;
}

/// Captures pixels directly from the live HTML5 <video> element rendered by camera_web
/// and returns a normalized [3, 128, 128] CHW Float32List for real CNN inference.
Future<Float32List?> grabWebVideoFrameChw() async {
  final video = _findVideo();
  if (video == null || video.videoWidth == 0 || video.videoHeight == 0) {
    return null;
  }

  const size = CourtPulseCnnEngine.inputSize;
  _offscreenCanvas ??= web.HTMLCanvasElement()
    ..width = size
    ..height = size;

  final ctx = _offscreenCanvas!.getContext('2d') as web.CanvasRenderingContext2D?;
  if (ctx == null) return null;

  ctx.drawImage(video, 0, 0, size, size);
  final imgData = ctx.getImageData(0, 0, size, size);
  final rgba = imgData.data.toDart;
  return CourtPulseCnnEngine.chwFromRgbaBytes(Uint8List.view(rgba.buffer), size, size);
}

void broadcastTvStateJson(String json) {
  try {
    _tvChannel ??= web.BroadcastChannel('courtpulse_interactive_tv');
    _tvChannel!.postMessage(json.toJS);
  } catch (_) {}
}

void listenTvStateJson(void Function(String json) onData) {
  try {
    _tvChannel ??= web.BroadcastChannel('courtpulse_interactive_tv');
    _tvChannel!.onmessage = (web.MessageEvent event) {
      final data = event.data;
      if (data != null && data.isA<JSString>()) {
        onData((data as JSString).toDart);
      }
    }.toJS;
  } catch (_) {}
}

bool isTvModeUrl() {
  try {
    final search = web.window.location.search;
    return search.contains('tv=1') || search.contains('mode=tv');
  } catch (_) {
    return false;
  }
}

void triggerUrlDownload(String url) {
  try {
    final a = web.HTMLAnchorElement()
      ..href = url
      ..target = '_blank'
      ..rel = 'noopener';
    web.document.body?.append(a);
    a.click();
    a.remove();
  } catch (_) {}
}
