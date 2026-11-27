import 'dart:typed_data';

/// Native platforms use CameraController.startImageStream directly.
Future<Float32List?> grabWebVideoFrameChw() async => null;

void broadcastTvStateJson(String json) {}
void listenTvStateJson(void Function(String json) onData) {}
bool isTvModeUrl() => false;
void triggerUrlDownload(String url) {}
