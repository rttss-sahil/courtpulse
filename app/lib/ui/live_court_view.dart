import 'dart:async';
import 'dart:math' as math;
import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import '../services/match_store.dart';
import '../vision/court_test_feed.dart';
import '../vision/courtpulse_cnn_engine.dart';
import '../vision/web_frame_grabber.dart';
import 'detection_overlay_painter.dart';

class LiveCourtView extends StatefulWidget {
  final CourtPulseCnnEngine engine;
  const LiveCourtView({super.key, required this.engine});

  @override
  State<LiveCourtView> createState() => _LiveCourtViewState();
}

class _LiveCourtViewState extends State<LiveCourtView> {
  CameraController? _cameraController;
  List<CameraDescription> _cameras = [];
  int _selectedCameraIdx = 0;
  bool _useLiveCamera = false;
  String? _cameraError;
  bool _isCalibrating = false;
  int? _draggingCornerIdx;

  final CourtTestFeed _testFeed = CourtTestFeed();
  CourtSimState? _lastSimState;
  Timer? _loopTimer;
  bool _busyInference = false;
  DateTime _lastNativeStreamEval = DateTime.fromMillisecondsSinceEpoch(0);

  @override
  void initState() {
    super.initState();
    _startInferenceLoop();
    WidgetsBinding.instance.addPostFrameCallback((_) => _autoStartCamera());
  }

  Future<void> _autoStartCamera() async {
    try {
      _cameras = await availableCameras();
      if (_cameras.isEmpty) return;
      final backIdx = _cameras.indexWhere((c) => c.lensDirection == CameraLensDirection.back);
      _selectedCameraIdx = backIdx >= 0 ? backIdx : 0;
      await _initCameraAt(_selectedCameraIdx);
    } on MissingPluginException {
      // Headless unit test environment: remain cleanly on COURT FEED
    } on CameraException catch (e) {
      if (mounted) {
        setState(() => _cameraError = 'Camera unavailable (${e.code}): tap LIVE CAM to retry.');
      }
    } catch (e) {
      if (mounted) {
        setState(() => _cameraError = 'Camera start paused: tap LIVE CAM to enable.');
      }
    }
  }

  @override
  void dispose() {
    _loopTimer?.cancel();
    _cameraController?.dispose();
    super.dispose();
  }

  void _startInferenceLoop() {
    _loopTimer?.cancel();
    _loopTimer = Timer.periodic(const Duration(milliseconds: 140), (_) async {
      if (!mounted || !widget.engine.isLoaded || _busyInference) return;
      if (_useLiveCamera) {
        if (kIsWeb) {
          _busyInference = true;
          try {
            final chw = await grabWebVideoFrameChw();
            if (chw != null) _runEngineOnTensor(chw);
          } finally {
            _busyInference = false;
          }
        }
        return;
      }

      // Simulated court pixel stream -> fed into REAL CourtVisionNet CNN weights
      _busyInference = true;
      try {
        final cal = MatchStore.instance.calibration.value;
        final sim = _testFeed.step(0.14, cal);
        _lastSimState = sim;
        _runEngineOnTensor(
          sim.chw128,
          simRallyIndex: sim.rallyIndex,
          simLandingPhase: sim.isLandingPhase,
        );
      } finally {
        _busyInference = false;
      }
    });
  }

  void _runEngineOnTensor(
    Float32List chw, {
    int? simRallyIndex,
    bool simLandingPhase = false,
  }) {
    MatchStore.instance.setLatestChwFrame(chw);
    final sw = Stopwatch()..start();
    final dets = widget.engine.detect(
      chw,
      enrolledPlayers: MatchStore.instance.enrolledPlayers.value,
      calibration: MatchStore.instance.calibration.value,
      confThreshold: 0.35,
    );
    sw.stop();

    MatchStore.instance.ingestDetections(
      dets,
      inferenceMs: sw.elapsedMicroseconds / 1000.0,
      simRallyIndex: simRallyIndex,
      simLandingPhase: simLandingPhase,
    );
    if (mounted) setState(() {});
  }

  Future<void> _toggleCameraMode() async {
    if (_useLiveCamera) {
      await _cameraController?.stopImageStream().catchError((_) {});
      await _cameraController?.dispose();
      _cameraController = null;
      setState(() {
        _useLiveCamera = false;
        _cameraError = null;
      });
      return;
    }

    try {
      _cameras = await availableCameras();
      if (_cameras.isEmpty) {
        setState(() => _cameraError = 'No physical camera found on this device.');
        return;
      }
      final backIdx = _cameras.indexWhere((c) => c.lensDirection == CameraLensDirection.back);
      if (_selectedCameraIdx == 0 && backIdx >= 0) {
        _selectedCameraIdx = backIdx;
      }
      await _initCameraAt(_selectedCameraIdx % _cameras.length);
    } catch (e) {
      setState(() => _cameraError = 'Camera init failed: $e');
    }
  }

  Future<void> _initCameraAt(int idx) async {
    await _cameraController?.dispose();
    final ctrl = CameraController(
      _cameras[idx],
      ResolutionPreset.medium,
      enableAudio: false,
    );
    await ctrl.initialize();
    _cameraController = ctrl;
    _selectedCameraIdx = idx;
    final sensorOrientation = _cameras[idx].sensorOrientation;

    if (!kIsWeb) {
      await ctrl.startImageStream((CameraImage img) {
        final now = DateTime.now();
        if (_busyInference || now.difference(_lastNativeStreamEval).inMilliseconds < 120) return;
        _lastNativeStreamEval = now;
        _busyInference = true;
        try {
          final chw = CourtPulseCnnEngine.chwFromCameraImage(
            img,
            sensorOrientation: sensorOrientation,
          );
          if (chw != null) _runEngineOnTensor(chw);
        } finally {
          _busyInference = false;
        }
      });
    }

    if (mounted) {
      _lastSimState = null;
      MatchStore.instance.clearSimulatedState();
      setState(() {
        _useLiveCamera = true;
        _cameraError = null;
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final store = MatchStore.instance;
    return ValueListenableBuilder<LiveMatchSnapshot>(
      valueListenable: store.live,
      builder: (context, snap, _) {
        final cal = store.calibration.value;
        final showSmashBanner = snap.lastSmashAlertAt != null &&
            DateTime.now().difference(snap.lastSmashAlertAt!).inSeconds < 3;

        return Column(
          children: [
            // 1. Broadcast Scoreboard Header
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
              decoration: const BoxDecoration(
                color: Color(0xFF0D131A),
                border: Border(bottom: BorderSide(color: Color(0xFF1E293B))),
              ),
              child: Row(
                children: [
                  _ScoreTile(
                    name: snap.playerAName,
                    score: snap.scoreA,
                    serving: snap.servingSide == 'A',
                    accent: const Color(0xFF10B981),
                    smashes: snap.smashCountA,
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Column(
                      children: [
                        Container(
                          padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                          decoration: BoxDecoration(
                            color: snap.lastCallVerdict.contains('OUT')
                                ? const Color(0xFFEF4444).withValues(alpha: 0.2)
                                : const Color(0xFF10B981).withValues(alpha: 0.16),
                            borderRadius: BorderRadius.circular(4),
                            border: Border.all(
                              color: snap.lastCallVerdict.contains('OUT')
                                  ? const Color(0xFFEF4444)
                                  : const Color(0xFF10B981),
                            ),
                          ),
                          child: Text(
                            snap.lastMarginCm != 0
                                ? '${snap.lastCallVerdict} (${snap.lastMarginCm.abs().toStringAsFixed(0)}cm)'
                                : snap.lastCallVerdict,
                            style: TextStyle(
                              color: snap.lastCallVerdict.contains('OUT')
                                  ? const Color(0xFFEF4444)
                                  : const Color(0xFF10B981),
                              fontSize: 10,
                              fontWeight: FontWeight.w800,
                              fontFamily: 'monospace',
                            ),
                          ),
                        ),
                        const SizedBox(height: 4),
                        Text(
                          _useLiveCamera
                              ? 'LIVE CAM • ${snap.detections.length} DETECTED • CNN ${snap.inferenceMs.toStringAsFixed(1)}ms'
                              : 'DEMO FEED • SHUTTLE ${snap.currentShuttleKmh.toStringAsFixed(0)} km/h • CNN ${snap.inferenceMs.toStringAsFixed(1)}ms',
                          style: TextStyle(
                            color: _useLiveCamera ? const Color(0xFF10B981) : const Color(0xFF94A3B8),
                            fontSize: 9.5,
                            fontWeight: _useLiveCamera ? FontWeight.bold : FontWeight.normal,
                            fontFamily: 'monospace',
                          ),
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(width: 8),
                  _ScoreTile(
                    name: snap.playerBName,
                    score: snap.scoreB,
                    serving: snap.servingSide == 'B',
                    accent: const Color(0xFF38BDF8),
                    smashes: snap.smashCountB,
                    alignRight: true,
                  ),
                ],
              ),
            ),

            // 2. Main Camera + CNN Bounding Rectangles Viewport
            Expanded(
              child: LayoutBuilder(
                builder: (context, constraints) {
                  final camActive = _useLiveCamera &&
                      _cameraController != null &&
                      _cameraController!.value.isInitialized;

                  double displayAspectRatio = constraints.maxWidth / math.max(1.0, constraints.maxHeight);
                  if (camActive) {
                    final rawAr = _cameraController!.value.aspectRatio;
                    final isPortraitUi = constraints.maxHeight > constraints.maxWidth;
                    final sensorRot = _cameraController!.description.sensorOrientation;
                    final swapped = !kIsWeb && isPortraitUi && (sensorRot == 90 || sensorRot == 270);
                    displayAspectRatio = swapped ? (1.0 / rawAr) : rawAr;
                  }

                  final fitW = math.min(
                    constraints.maxWidth,
                    constraints.maxHeight * displayAspectRatio,
                  );
                  final fitH = math.min(
                    constraints.maxHeight,
                    fitW / displayAspectRatio,
                  );

                  final activeSurface = GestureDetector(
                    onPanStart: _isCalibrating
                        ? (d) {
                            final norm = Offset(
                              (d.localPosition.dx / fitW).clamp(0.0, 1.0),
                              (d.localPosition.dy / fitH).clamp(0.0, 1.0),
                            );
                            int best = 0;
                            double bestDist = 999;
                            for (int i = 0; i < 4; i++) {
                              final dist = (cal.corners[i] - norm).distance;
                              if (dist < bestDist) {
                                bestDist = dist;
                                best = i;
                              }
                            }
                            if (bestDist < 0.16) _draggingCornerIdx = best;
                          }
                        : null,
                    onPanUpdate: _isCalibrating
                        ? (d) {
                            if (_draggingCornerIdx == null) return;
                            final updated = List<Offset>.from(cal.corners);
                            updated[_draggingCornerIdx!] = Offset(
                              (d.localPosition.dx / fitW).clamp(0.02, 0.98),
                              (d.localPosition.dy / fitH).clamp(0.05, 0.98),
                            );
                            store.saveCalibration(cal.copyWith(corners: updated));
                          }
                        : null,
                    onPanEnd: _isCalibrating ? (_) => _draggingCornerIdx = null : null,
                    child: SizedBox(
                      width: fitW,
                      height: fitH,
                      child: Stack(
                        fit: StackFit.expand,
                        children: [
                          if (camActive)
                            CameraPreview(_cameraController!)
                          else if (_lastSimState != null)
                            CustomPaint(
                              painter: CourtSimPreviewPainter(
                                player1: _lastSimState!.player1Norm,
                                player2: _lastSimState!.player2Norm,
                                shuttle: _lastSimState!.shuttleNorm,
                                calibration: cal,
                              ),
                            )
                          else
                            Container(color: const Color(0xFF090D12)),

                          // Bounding Rectangles + Probability % + Court Boundaries aligned 1:1 with frame
                          CustomPaint(
                            painter: DetectionOverlayPainter(
                              detections: snap.detections,
                              shuttleTrail: snap.shuttleTrail,
                              calibration: cal,
                              showCalibrationHandles: _isCalibrating,
                              lastCallVerdict: snap.lastCallVerdict,
                            ),
                          ),
                        ],
                      ),
                    ),
                  );

                  return Container(
                    color: const Color(0xFF06090D),
                    child: Stack(
                      fit: StackFit.expand,
                      children: [
                        Center(child: activeSurface),

                        // Top-left Source Switcher
                        Positioned(
                          top: 8,
                          left: 8,
                          child: Row(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              _HudChip(
                                icon: _useLiveCamera ? Icons.videocam : Icons.smart_display_outlined,
                                label: _useLiveCamera ? 'LIVE CAMERA' : 'DEMO MATCH',
                                active: _useLiveCamera,
                                onTap: _toggleCameraMode,
                              ),
                              if (_useLiveCamera && _cameras.length > 1) ...[
                                const SizedBox(width: 6),
                                _HudChip(
                                  icon: Icons.cameraswitch_outlined,
                                  label: 'FLIP',
                                  onTap: () => _initCameraAt((_selectedCameraIdx + 1) % _cameras.length),
                                ),
                              ],
                            ],
                          ),
                        ),

                        // Top-right Boundary Calibration & Singles/Doubles
                        Positioned(
                          top: 8,
                          right: 8,
                          child: Row(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              _HudChip(
                                icon: Icons.crop_free,
                                label: _isCalibrating ? 'DONE' : 'CORNERS',
                                active: _isCalibrating,
                                onTap: () => setState(() => _isCalibrating = !_isCalibrating),
                              ),
                              const SizedBox(width: 6),
                              _HudChip(
                                icon: Icons.grid_on,
                                label: cal.isDoubles ? 'DOUBLES' : 'SINGLES',
                                onTap: () => store.saveCalibration(cal.copyWith(isDoubles: !cal.isDoubles)),
                              ),
                            ],
                          ),
                        ),

                        if (_isCalibrating)
                          Positioned(
                            top: 44,
                            left: 0,
                            right: 0,
                            child: Center(
                              child: Container(
                                padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                                decoration: BoxDecoration(
                                  color: const Color(0xFF10B981).withValues(alpha: 0.9),
                                  borderRadius: BorderRadius.circular(4),
                                ),
                                child: const Text(
                                  'DRAG TL / TR / BR / BL CORNERS TO MATCH COURT LINES',
                                  style: TextStyle(
                                    color: Color(0xFF090D12),
                                    fontSize: 9.5,
                                    fontWeight: FontWeight.w900,
                                    fontFamily: 'monospace',
                                  ),
                                ),
                              ),
                            ),
                          ),

                        if (showSmashBanner && !_isCalibrating)
                          Positioned(
                            top: 52,
                            left: 0,
                            right: 0,
                            child: Center(
                              child: Container(
                                padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 6),
                                decoration: BoxDecoration(
                                  color: const Color(0xFFF59E0B),
                                  borderRadius: BorderRadius.circular(4),
                                ),
                                child: Text(
                                  'SMASH ALERT • PEAK ${snap.peakSmashKmh.toStringAsFixed(0)} km/h',
                                  style: const TextStyle(
                                    color: Color(0xFF090D12),
                                    fontWeight: FontWeight.w900,
                                    fontSize: 11.5,
                                    fontFamily: 'monospace',
                                  ),
                                ),
                              ),
                            ),
                          ),

                        if (_cameraError != null)
                          Positioned(
                            bottom: 10,
                            left: 10,
                            right: 10,
                            child: Container(
                              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
                              decoration: BoxDecoration(
                                color: const Color(0xFF0E151F).withValues(alpha: 0.95),
                                borderRadius: BorderRadius.circular(6),
                                border: Border.all(color: const Color(0xFFEF4444)),
                              ),
                              child: Row(
                                children: [
                                  const Icon(Icons.videocam_off, color: Color(0xFFEF4444), size: 16),
                                  const SizedBox(width: 8),
                                  Expanded(
                                    child: Text(
                                      _cameraError!,
                                      style: const TextStyle(color: Colors.white, fontSize: 10.5, fontFamily: 'monospace'),
                                    ),
                                  ),
                                  const SizedBox(width: 8),
                                  InkWell(
                                    onTap: _toggleCameraMode,
                                    child: Container(
                                      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                                      decoration: BoxDecoration(
                                        color: const Color(0xFF10B981),
                                        borderRadius: BorderRadius.circular(4),
                                      ),
                                      child: const Text(
                                        'ENABLE CAM',
                                        style: TextStyle(color: Color(0xFF090D12), fontSize: 10, fontWeight: FontWeight.w900, fontFamily: 'monospace'),
                                      ),
                                    ),
                                  ),
                                  const SizedBox(width: 6),
                                  InkWell(
                                    onTap: () => setState(() => _cameraError = null),
                                    child: const Icon(Icons.close, color: Color(0xFF94A3B8), size: 16),
                                  ),
                                ],
                              ),
                            ),
                          ),
                      ],
                    ),
                  );
                },
              ),
            ),

            // 3. Tactical Guidance + Manual Score Override Bar
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
              decoration: const BoxDecoration(
                color: Color(0xFF0D131A),
                border: Border(top: BorderSide(color: Color(0xFF1E293B))),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      const Icon(Icons.assistant_navigation, size: 14, color: Color(0xFFF59E0B)),
                      const SizedBox(width: 6),
                      Expanded(
                        child: Text(
                          snap.activeGuidance,
                          style: const TextStyle(
                            color: Color(0xFFE2E8F0),
                            fontSize: 11,
                            fontFamily: 'monospace',
                          ),
                          maxLines: 2,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 8),
                  Row(
                    children: [
                      Expanded(
                        child: _ActionBtn(
                          label: '+1 ${snap.playerAName}',
                          color: const Color(0xFF10B981),
                          onTap: () => store.awardPoint(winnerSide: 'A', callVerdict: 'MANUAL +1'),
                        ),
                      ),
                      const SizedBox(width: 8),
                      Expanded(
                        child: _ActionBtn(
                          label: '+1 ${snap.playerBName}',
                          color: const Color(0xFF38BDF8),
                          onTap: () => store.awardPoint(winnerSide: 'B', callVerdict: 'MANUAL +1'),
                        ),
                      ),
                      const SizedBox(width: 8),
                      _ActionBtn(
                        label: 'UNDO',
                        color: const Color(0xFF94A3B8),
                        onTap: () => store.undoLastPoint(),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ],
        );
      },
    );
  }
}

class _ScoreTile extends StatelessWidget {
  final String name;
  final int score;
  final bool serving;
  final Color accent;
  final int smashes;
  final bool alignRight;

  const _ScoreTile({
    required this.name,
    required this.score,
    required this.serving,
    required this.accent,
    required this.smashes,
    this.alignRight = false,
  });

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        if (!alignRight) ...[
          Text(
            '$score',
            style: TextStyle(color: accent, fontSize: 26, fontWeight: FontWeight.w900, fontFamily: 'monospace'),
          ),
          const SizedBox(width: 8),
        ],
        Column(
          crossAxisAlignment: alignRight ? CrossAxisAlignment.end : CrossAxisAlignment.start,
          children: [
            Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                if (serving)
                  Container(
                    width: 6,
                    height: 6,
                    margin: const EdgeInsets.only(right: 4),
                    decoration: BoxDecoration(color: accent, shape: BoxShape.circle),
                  ),
                ConstrainedBox(
                  constraints: const BoxConstraints(maxWidth: 76),
                  child: Text(
                    name.toUpperCase(),
                    style: const TextStyle(color: Colors.white, fontSize: 11, fontWeight: FontWeight.bold, fontFamily: 'monospace'),
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
              ],
            ),
            Text(
              'SMASHES: $smashes',
              style: const TextStyle(color: Color(0xFF94A3B8), fontSize: 9.5, fontFamily: 'monospace'),
            ),
          ],
        ),
        if (alignRight) ...[
          const SizedBox(width: 8),
          Text(
            '$score',
            style: TextStyle(color: accent, fontSize: 26, fontWeight: FontWeight.w900, fontFamily: 'monospace'),
          ),
        ],
      ],
    );
  }
}

class _HudChip extends StatelessWidget {
  final IconData icon;
  final String label;
  final bool active;
  final VoidCallback onTap;

  const _HudChip({required this.icon, required this.label, this.active = false, required this.onTap});

  @override
  Widget build(BuildContext context) {
    return InkWell(
      onTap: onTap,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 5),
        decoration: BoxDecoration(
          color: active ? const Color(0xFF10B981) : const Color(0xFF090D12).withValues(alpha: 0.85),
          borderRadius: BorderRadius.circular(5),
          border: Border.all(color: active ? const Color(0xFF10B981) : const Color(0xFF334155)),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(icon, size: 13, color: active ? const Color(0xFF090D12) : Colors.white),
            const SizedBox(width: 4),
            Text(
              label,
              style: TextStyle(
                color: active ? const Color(0xFF090D12) : Colors.white,
                fontSize: 10,
                fontWeight: FontWeight.bold,
                fontFamily: 'monospace',
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _ActionBtn extends StatelessWidget {
  final String label;
  final Color color;
  final VoidCallback onTap;

  const _ActionBtn({required this.label, required this.color, required this.onTap});

  @override
  Widget build(BuildContext context) {
    return InkWell(
      onTap: onTap,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 7),
        decoration: BoxDecoration(
          color: color.withValues(alpha: 0.14),
          borderRadius: BorderRadius.circular(5),
          border: Border.all(color: color.withValues(alpha: 0.7)),
        ),
        child: Center(
          child: Text(
            label,
            style: TextStyle(color: color, fontSize: 10.5, fontWeight: FontWeight.w800, fontFamily: 'monospace'),
            overflow: TextOverflow.ellipsis,
          ),
        ),
      ),
    );
  }
}
