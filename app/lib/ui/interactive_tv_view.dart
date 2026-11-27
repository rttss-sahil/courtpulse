import 'dart:convert';
import 'package:flutter/material.dart';
import '../models/vision_models.dart';
import '../services/match_store.dart';
import '../vision/web_frame_grabber.dart';
import 'detection_overlay_painter.dart';

/// Interactive TV Broadcast & Spectator View
/// Designed for Smart TVs, courtside displays, or second screens (?tv=1).
/// Shows live camera detections + bounding boxes, top-down BWF court radar,
/// smash speed telemetry, and point-by-point interactive checkout.
class InteractiveTvView extends StatefulWidget {
  const InteractiveTvView({super.key});

  @override
  State<InteractiveTvView> createState() => _InteractiveTvViewState();
}

class _InteractiveTvViewState extends State<InteractiveTvView> {
  LiveMatchSnapshot? _remoteBroadcast;
  int? _selectedReplayPointIdx;

  @override
  void initState() {
    super.initState();
    listenTvStateJson((jsonStr) {
      try {
        final decoded = jsonDecode(jsonStr) as Map<String, dynamic>;
        if (mounted) {
          setState(() => _remoteBroadcast = LiveMatchSnapshot.fromBroadcastJson(decoded));
        }
      } catch (_) {}
    });
  }

  @override
  Widget build(BuildContext context) {
    final store = MatchStore.instance;
    return ValueListenableBuilder<LiveMatchSnapshot>(
      valueListenable: store.live,
      builder: (context, localSnap, _) {
        final snap = _remoteBroadcast ?? localSnap;
        final points = store.savedPoints.value;
        final replayPoint = (_selectedReplayPointIdx != null && _selectedReplayPointIdx! < points.length)
            ? points[_selectedReplayPointIdx!]
            : (points.isNotEmpty ? points.last : null);

        return Scaffold(
          backgroundColor: const Color(0xFF06090D),
          body: SafeArea(
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Column(
                children: [
                  // Top Broadcast Scoreboard Bar
                  Container(
                    padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
                    decoration: BoxDecoration(
                      color: const Color(0xFF0E151F),
                      borderRadius: BorderRadius.circular(8),
                      border: Border.all(color: const Color(0xFF1E293B)),
                    ),
                    child: Row(
                      children: [
                        Container(
                          padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                          decoration: BoxDecoration(
                            color: const Color(0xFFEF4444),
                            borderRadius: BorderRadius.circular(4),
                          ),
                          child: const Text(
                            'TV LIVE',
                            style: TextStyle(color: Colors.white, fontSize: 10, fontWeight: FontWeight.w900, fontFamily: 'monospace'),
                          ),
                        ),
                        const SizedBox(width: 10),
                        Expanded(
                          child: FittedBox(
                            fit: BoxFit.scaleDown,
                            child: Row(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                Text(
                                  '${snap.playerAName.toUpperCase()}  ${snap.scoreA}',
                                  style: const TextStyle(color: Color(0xFF10B981), fontSize: 18, fontWeight: FontWeight.w900, fontFamily: 'monospace'),
                                ),
                                const Padding(
                                  padding: EdgeInsets.symmetric(horizontal: 10),
                                  child: Text('VS', style: TextStyle(color: Color(0xFF94A3B8), fontSize: 11, fontFamily: 'monospace')),
                                ),
                                Text(
                                  '${snap.scoreB}  ${snap.playerBName.toUpperCase()}',
                                  style: const TextStyle(color: Color(0xFF38BDF8), fontSize: 18, fontWeight: FontWeight.w900, fontFamily: 'monospace'),
                                ),
                              ],
                            ),
                          ),
                        ),
                        const SizedBox(width: 8),
                        Text(
                          '${snap.peakSmashKmh.toStringAsFixed(0)} km/h',
                          style: const TextStyle(color: Color(0xFFF59E0B), fontSize: 11, fontWeight: FontWeight.bold, fontFamily: 'monospace'),
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 10),

                  // Main Split Broadcast Viewport: Left = Live Vision Detections | Right = 2D Court Radar & Point Checkout
                  Expanded(
                    child: LayoutBuilder(
                      builder: (context, constraints) {
                        final isWide = constraints.maxWidth > 680;
                        final visionCard = Container(
                          decoration: BoxDecoration(
                            color: const Color(0xFF0B1118),
                            borderRadius: BorderRadius.circular(8),
                            border: Border.all(color: const Color(0xFF1E293B)),
                          ),
                          child: ClipRRect(
                            borderRadius: BorderRadius.circular(8),
                            child: Stack(
                              fit: StackFit.expand,
                              children: [
                                CustomPaint(
                                  painter: DetectionOverlayPainter(
                                    detections: snap.detections,
                                    shuttleTrail: snap.shuttleTrail,
                                    calibration: store.calibration.value,
                                    lastCallVerdict: snap.lastCallVerdict,
                                  ),
                                ),
                                Positioned(
                                  bottom: 8,
                                  left: 10,
                                  right: 10,
                                  child: Container(
                                    padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
                                    color: const Color(0xFF090D12).withValues(alpha: 0.85),
                                    child: Text(
                                      'MOVE CUE: ${snap.activeGuidance}',
                                      style: const TextStyle(color: Color(0xFFF59E0B), fontSize: 11, fontFamily: 'monospace'),
                                    ),
                                  ),
                                ),
                              ],
                            ),
                          ),
                        );

                        final radarCard = Container(
                          padding: const EdgeInsets.all(10),
                          decoration: BoxDecoration(
                            color: const Color(0xFF0E151F),
                            borderRadius: BorderRadius.circular(8),
                            border: Border.all(color: const Color(0xFF1E293B)),
                          ),
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Row(
                                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                                children: [
                                  const Text(
                                    'BWF 2D COURT RADAR',
                                    style: TextStyle(color: Color(0xFF10B981), fontSize: 11, fontWeight: FontWeight.bold, fontFamily: 'monospace'),
                                  ),
                                  Text(
                                    replayPoint != null ? 'PT #${replayPoint.pointNumber}: ${replayPoint.callVerdict}' : 'LIVE TRACKING',
                                    style: const TextStyle(color: Color(0xFF94A3B8), fontSize: 10, fontFamily: 'monospace'),
                                  ),
                                ],
                              ),
                              const SizedBox(height: 8),
                              Expanded(
                                child: CustomPaint(
                                  size: Size.infinite,
                                  painter: _BwfTopDownRadarPainter(
                                    detections: snap.detections,
                                    points: points,
                                    highlightedPoint: replayPoint,
                                    isDoubles: snap.isDoubles,
                                  ),
                                ),
                              ),
                              const SizedBox(height: 8),
                              // Interactive Point Checkout Strip for Spectators
                              if (points.isNotEmpty)
                                SizedBox(
                                  height: 32,
                                  child: ListView.separated(
                                    scrollDirection: Axis.horizontal,
                                    itemCount: points.length,
                                    separatorBuilder: (_, _) => const SizedBox(width: 6),
                                    itemBuilder: (context, idx) {
                                      final pt = points[idx];
                                      final selected = _selectedReplayPointIdx == idx;
                                      return InkWell(
                                        onTap: () => setState(() => _selectedReplayPointIdx = idx),
                                        child: Container(
                                          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
                                          decoration: BoxDecoration(
                                            color: selected ? const Color(0xFF10B981) : const Color(0xFF16202C),
                                            borderRadius: BorderRadius.circular(4),
                                            border: Border.all(color: const Color(0xFF334155)),
                                          ),
                                          child: Text(
                                            '#${pt.pointNumber} ${pt.scoreA}-${pt.scoreB} (${pt.callVerdict})',
                                            style: TextStyle(
                                              color: selected ? Colors.black : Colors.white,
                                              fontSize: 10,
                                              fontWeight: FontWeight.bold,
                                              fontFamily: 'monospace',
                                            ),
                                          ),
                                        ),
                                      );
                                    },
                                  ),
                                ),
                            ],
                          ),
                        );

                        if (isWide) {
                          return Row(
                            children: [
                              Expanded(flex: 3, child: visionCard),
                              const SizedBox(width: 10),
                              Expanded(flex: 2, child: radarCard),
                            ],
                          );
                        }
                        return Column(
                          children: [
                            Expanded(flex: 3, child: visionCard),
                            const SizedBox(height: 10),
                            Expanded(flex: 2, child: radarCard),
                          ],
                        );
                      },
                    ),
                  ),
                ],
              ),
            ),
          ),
        );
      },
    );
  }
}

class _BwfTopDownRadarPainter extends CustomPainter {
  final List<DetectedObject> detections;
  final List<SavedPointRecord> points;
  final SavedPointRecord? highlightedPoint;
  final bool isDoubles;

  _BwfTopDownRadarPainter({
    required this.detections,
    required this.points,
    this.highlightedPoint,
    this.isDoubles = false,
  });

  @override
  void paint(Canvas canvas, Size size) {
    // Aspect ratio 6.10m x 13.40m
    final courtH = size.height - 16;
    final courtW = (courtH * (6.10 / 13.40)).clamp(40.0, size.width - 16);
    final left = (size.width - courtW) / 2;
    const top = 8.0;
    final rect = Rect.fromLTWH(left, top, courtW, courtH);

    canvas.drawRect(rect, Paint()..color = const Color(0xFF124D35));
    canvas.drawRect(rect, Paint()..color = Colors.white..style = PaintingStyle.stroke..strokeWidth = 1.6);

    // Singles sidelines
    final inset = (0.46 / 6.10) * courtW;
    canvas.drawLine(Offset(left + inset, top), Offset(left + inset, top + courtH), Paint()..color = Colors.white54);
    canvas.drawLine(Offset(left + courtW - inset, top), Offset(left + courtW - inset, top + courtH), Paint()..color = Colors.white54);

    // Net line
    final netY = top + courtH / 2;
    canvas.drawLine(Offset(left - 4, netY), Offset(left + courtW + 4, netY), Paint()..color = const Color(0xFFF59E0B)..strokeWidth = 2.0);

    // Plot all saved landing dots
    for (final pt in points) {
      final lx = left + (pt.landingCourtMeters.dx / 6.10).clamp(-0.1, 1.1) * courtW;
      final ly = top + (pt.landingCourtMeters.dy / 13.40).clamp(-0.05, 1.05) * courtH;
      final isHighlighted = highlightedPoint?.pointNumber == pt.pointNumber;
      final dotColor = pt.callVerdict.contains('OUT') ? const Color(0xFFEF4444) : const Color(0xFF10B981);
      canvas.drawCircle(Offset(lx, ly), isHighlighted ? 6.5 : 3.5, Paint()..color = dotColor);
      if (isHighlighted) {
        canvas.drawCircle(Offset(lx, ly), 10, Paint()..color = Colors.white..style = PaintingStyle.stroke..strokeWidth = 1.5);
      }
    }

    // Plot live detected players & shuttle on top-down court
    for (final d in detections) {
      final cm = d.courtMeters;
      if (cm == null) continue;
      final px = left + (cm.dx / 6.10).clamp(-0.15, 1.15) * courtW;
      final py = top + (cm.dy / 13.40).clamp(-0.1, 1.1) * courtH;
      if (d.label == DetectionLabel.player) {
        canvas.drawCircle(Offset(px, py), 6.0, Paint()..color = const Color(0xFF38BDF8));
      } else if (d.label == DetectionLabel.shuttlecock) {
        canvas.drawCircle(Offset(px, py), 4.5, Paint()..color = const Color(0xFFF59E0B));
      }
    }
  }

  @override
  bool shouldRepaint(covariant _BwfTopDownRadarPainter oldDelegate) => true;
}
