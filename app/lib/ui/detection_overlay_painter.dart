import 'dart:math' as math;
import 'package:flutter/material.dart';
import '../models/vision_models.dart';

/// Paints bounding rectangles with exact probability %, shuttle trajectory trail,
/// and 4-corner calibrated BWF court boundaries over any camera or TV frame.
class DetectionOverlayPainter extends CustomPainter {
  final List<DetectedObject> detections;
  final List<Offset> shuttleTrail;
  final CourtCalibration calibration;
  final bool showCalibrationHandles;
  final String lastCallVerdict;

  DetectionOverlayPainter({
    required this.detections,
    required this.shuttleTrail,
    required this.calibration,
    this.showCalibrationHandles = false,
    this.lastCallVerdict = 'READY',
  });

  @override
  void paint(Canvas canvas, Size size) {
    _drawCourtBoundaries(canvas, size);
    _drawShuttleTrail(canvas, size);
    _drawDetectionBoxes(canvas, size);
  }

  void _drawCourtBoundaries(Canvas canvas, Size size) {
    if (calibration.corners.length != 4) return;
    final pts = calibration.corners
        .map((p) => Offset(p.dx * size.width, p.dy * size.height))
        .toList();

    final isOut = lastCallVerdict.contains('OUT');
    final boundaryColor = isOut
        ? const Color(0xFFEF4444)
        : const Color(0xFF10B981);

    final boundaryPaint = Paint()
      ..color = boundaryColor.withValues(alpha: showCalibrationHandles ? 0.95 : 0.65)
      ..style = PaintingStyle.stroke
      ..strokeWidth = showCalibrationHandles ? 2.5 : 1.6;

    final path = Path()
      ..moveTo(pts[0].dx, pts[0].dy)
      ..lineTo(pts[1].dx, pts[1].dy)
      ..lineTo(pts[2].dx, pts[2].dy)
      ..lineTo(pts[3].dx, pts[3].dy)
      ..close();
    canvas.drawPath(path, boundaryPaint);

    // Draw net line at perspective midpoint (~46% down side edges)
    final netL = Offset.lerp(pts[0], pts[3], 0.46)!;
    final netR = Offset.lerp(pts[1], pts[2], 0.46)!;
    canvas.drawLine(
      netL,
      netR,
      Paint()
        ..color = Colors.white.withValues(alpha: 0.45)
        ..strokeWidth = 1.4,
    );

    if (showCalibrationHandles) {
      const labels = ['TL', 'TR', 'BR', 'BL'];
      for (int i = 0; i < 4; i++) {
        canvas.drawCircle(
          pts[i],
          11,
          Paint()..color = const Color(0xFF090D12).withValues(alpha: 0.85),
        );
        canvas.drawCircle(
          pts[i],
          11,
          Paint()
            ..color = const Color(0xFF10B981)
            ..style = PaintingStyle.stroke
            ..strokeWidth = 2.0,
        );
        final tp = TextPainter(
          text: TextSpan(
            text: labels[i],
            style: const TextStyle(
              color: Color(0xFF10B981),
              fontSize: 9,
              fontWeight: FontWeight.bold,
              fontFamily: 'monospace',
            ),
          ),
          textDirection: TextDirection.ltr,
        )..layout();
        tp.paint(canvas, Offset(pts[i].dx - tp.width / 2, pts[i].dy - tp.height / 2));
      }
    }
  }

  void _drawShuttleTrail(Canvas canvas, Size size) {
    if (shuttleTrail.length < 2) return;
    for (int i = 1; i < shuttleTrail.length; i++) {
      final t = i / shuttleTrail.length;
      final p0 = Offset(shuttleTrail[i - 1].dx * size.width, shuttleTrail[i - 1].dy * size.height);
      final p1 = Offset(shuttleTrail[i].dx * size.width, shuttleTrail[i].dy * size.height);
      canvas.drawLine(
        p0,
        p1,
        Paint()
          ..color = const Color(0xFFF59E0B).withValues(alpha: 0.25 + 0.75 * t)
          ..strokeWidth = 1.2 + 2.2 * t
          ..strokeCap = StrokeCap.round,
      );
    }
  }

  void _drawDetectionBoxes(Canvas canvas, Size size) {
    final placedLabels = <Rect>[];
    for (final det in detections) {
      final rect = Rect.fromLTRB(
        det.normalizedRect.left * size.width,
        det.normalizedRect.top * size.height,
        det.normalizedRect.right * size.width,
        det.normalizedRect.bottom * size.height,
      );

      final color = det.label.color;
      // Subtle translucent box fill
      canvas.drawRect(
        rect,
        Paint()..color = color.withValues(alpha: 0.08),
      );
      // Crisp 1.8px bounding rectangle
      canvas.drawRect(
        rect,
        Paint()
          ..color = color
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.8,
      );

      // Corner ticks for broadcast readability
      const tick = 6.0;
      final tickPaint = Paint()
        ..color = Colors.white
        ..strokeWidth = 2.0;
      canvas.drawLine(rect.topLeft, rect.topLeft + const Offset(tick, 0), tickPaint);
      canvas.drawLine(rect.topLeft, rect.topLeft + const Offset(0, tick), tickPaint);
      canvas.drawLine(rect.bottomRight, rect.bottomRight - const Offset(tick, 0), tickPaint);
      canvas.drawLine(rect.bottomRight, rect.bottomRight - const Offset(0, tick), tickPaint);

      // Probability % Badge with non-overlapping placement
      final tp = TextPainter(
        text: TextSpan(
          text: det.badgeText,
          style: const TextStyle(
            color: Color(0xFF090D12),
            fontSize: 10,
            fontWeight: FontWeight.w800,
            fontFamily: 'monospace',
          ),
        ),
        textDirection: TextDirection.ltr,
      )..layout();

      final badgeW = tp.width + 8;
      final badgeH = tp.height + 3;
      final maxX = math.max(2.0, size.width - badgeW - 2);
      final maxY = math.max(2.0, size.height - badgeH - 2);
      final labelX = rect.left.clamp(2.0, maxX).toDouble();
      var labelY = (rect.top - badgeH - 2).clamp(2.0, maxY).toDouble();
      var labelRect = Rect.fromLTWH(labelX, labelY, badgeW, badgeH);

      // Avoid colliding with previously drawn badges (e.g. Player & Face boxes)
      for (int attempt = 0; attempt < 4; attempt++) {
        final overlaps = placedLabels.any((p) => p.overlaps(labelRect));
        if (!overlaps) break;
        final candidateBelow = (rect.bottom + 2).clamp(2.0, maxY).toDouble();
        final candidateUp = (labelY - badgeH - 2).clamp(2.0, maxY).toDouble();
        if (attempt == 0 && det.label == DetectionLabel.face) {
          labelY = candidateBelow;
        } else if (candidateUp > 2.0) {
          labelY = candidateUp;
        } else {
          labelY = (labelY + badgeH + 2).clamp(2.0, maxY).toDouble();
        }
        labelRect = Rect.fromLTWH(labelX, labelY, badgeW, badgeH);
      }
      placedLabels.add(labelRect);

      canvas.drawRRect(
        RRect.fromRectAndRadius(labelRect, const Radius.circular(3)),
        Paint()..color = color,
      );
      tp.paint(canvas, Offset(labelRect.left + 4, labelRect.top + 1.5));
    }
  }

  @override
  bool shouldRepaint(covariant DetectionOverlayPainter oldDelegate) => true;
}

/// High-resolution preview painter for Simulated Court Test Feed
class CourtSimPreviewPainter extends CustomPainter {
  final Offset player1;
  final Offset player2;
  final Offset shuttle;
  final CourtCalibration calibration;

  CourtSimPreviewPainter({
    required this.player1,
    required this.player2,
    required this.shuttle,
    required this.calibration,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final w = size.width;
    final h = size.height;
    final c = calibration.corners.map((p) => Offset(p.dx * w, p.dy * h)).toList();

    // Arena wall & green court mat
    canvas.drawRect(Rect.fromLTWH(0, 0, w, c[0].dy), Paint()..color = const Color(0xFF151C26));
    canvas.drawRect(Rect.fromLTWH(0, c[0].dy, w, h - c[0].dy), Paint()..color = const Color(0xFF0F3D2A));

    final courtPath = Path()
      ..moveTo(c[0].dx, c[0].dy)
      ..lineTo(c[1].dx, c[1].dy)
      ..lineTo(c[2].dx, c[2].dy)
      ..lineTo(c[3].dx, c[3].dy)
      ..close();
    canvas.drawPath(courtPath, Paint()..color = const Color(0xFF145A3D));
    canvas.drawPath(
      courtPath,
      Paint()
        ..color = Colors.white.withValues(alpha: 0.85)
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.0,
    );

    // Center line & service lines
    canvas.drawLine(Offset.lerp(c[0], c[1], 0.5)!, Offset.lerp(c[3], c[2], 0.5)!, Paint()..color = Colors.white54..strokeWidth = 1.2);

    // Net
    final netL = Offset.lerp(c[0], c[3], 0.46)!;
    final netR = Offset.lerp(c[1], c[2], 0.46)!;
    canvas.drawLine(netL, netR, Paint()..color = Colors.white..strokeWidth = 2.5);

    // Player 2 (Far)
    final p2 = Offset(player2.dx * w, player2.dy * h);
    canvas.drawRect(Rect.fromCenter(center: p2, width: w * 0.08, height: h * 0.11), Paint()..color = const Color(0xFF328CF0));
    canvas.drawCircle(p2 - Offset(0, h * 0.075), w * 0.028, Paint()..color = const Color(0xFFD7A582));

    // Player 1 (Near - Sahil)
    final p1 = Offset(player1.dx * w, player1.dy * h);
    canvas.drawRect(Rect.fromCenter(center: p1, width: w * 0.11, height: h * 0.14), Paint()..color = const Color(0xFFE63E3E));
    canvas.drawCircle(p1 - Offset(0, h * 0.10), w * 0.036, Paint()..color = const Color(0xFFE0B28E));

    // Shuttlecock
    final sh = Offset(shuttle.dx * w, shuttle.dy * h);
    canvas.drawCircle(sh, 6.0, Paint()..color = Colors.white);
    canvas.drawCircle(sh + const Offset(0, 4), 3.2, Paint()..color = const Color(0xFFF59E0B));
  }

  @override
  bool shouldRepaint(covariant CourtSimPreviewPainter oldDelegate) => true;
}
