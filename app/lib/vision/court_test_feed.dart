import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui';
import '../models/vision_models.dart';
import 'courtpulse_cnn_engine.dart';

/// Generates an interactive live badminton rally RGB frame buffer [128x128]
/// matching the exact domain of CourtVisionNet so desktop/web users can test
/// real CNN object detection, boundary checking, smash speed, and TV replay
/// even when not physically standing at a court.
class CourtTestFeed {
  double _t = 0.0;
  int _rallyPhase = 0;

  double get phaseTime => _t;

  /// Advances simulation by dt seconds and returns normalized [3, 128, 128] CHW tensor
  /// plus a render state for crisp high-res preview canvas.
  CourtSimState step(double dt, CourtCalibration cal) {
    _t += dt;
    final cycle = _t % 5.5;
    _rallyPhase = (_t ~/ 5.5);

    // Shuttlecock trajectory across court (simulates clear -> smash -> near-line landing)
    final p1x = 0.50 + 0.16 * math.sin(_t * 1.4);
    const p1y = 0.74;
    final p2x = 0.50 - 0.15 * math.cos(_t * 1.1);
    const p2y = 0.37;

    double sx, sy;
    bool isSmash = false;
    bool isLanding = false;

    if (cycle < 1.8) {
      // High clear from near player to far player
      final u = cycle / 1.8;
      sx = p1x + (p2x - p1x) * u;
      sy = p1y + (p2y - p1y) * u - 0.16 * math.sin(u * math.pi);
    } else if (cycle < 3.2) {
      // Opponent drop / lift
      final u = (cycle - 1.8) / 1.4;
      sx = p2x + (p1x - p2x) * u;
      sy = p2y + (p1y - p2y) * u - 0.10 * math.sin(u * math.pi);
    } else if (cycle < 4.3) {
      // Fast steep smash toward corner line!
      isSmash = true;
      final u = (cycle - 3.2) / 1.1;
      final targetX = (_rallyPhase % 3 == 0) ? 0.89 : 0.77; // Alternate OUT vs IN!
      const targetY = 0.36;
      sx = p1x + (targetX - p1x) * u;
      sy = (p1y - 0.10) + (targetY - (p1y - 0.10)) * u;
    } else {
      isLanding = true;
      sx = (_rallyPhase % 3 == 0) ? 0.89 : 0.77;
      sy = 0.36;
    }

    final chw = _render128Chw(cal, p1x, p1y, p2x, p2y, sx, sy);
    return CourtSimState(
      chw128: chw,
      player1Norm: Offset(p1x, p1y),
      player2Norm: Offset(p2x, p2y),
      shuttleNorm: Offset(sx, sy),
      isSmashPhase: isSmash,
      isLandingPhase: isLanding,
      rallyIndex: _rallyPhase,
    );
  }

  Float32List _render128Chw(
    CourtCalibration cal,
    double p1x,
    double p1y,
    double p2x,
    double p2y,
    double sx,
    double sy,
  ) {
    const s = CourtPulseCnnEngine.inputSize;
    final buf = Uint8List(s * s * 4);

    void fillRect(int x1, int y1, int x2, int y2, int r, int g, int b) {
      final lx1 = x1.clamp(0, s - 1);
      final lx2 = x2.clamp(0, s - 1);
      final ly1 = y1.clamp(0, s - 1);
      final ly2 = y2.clamp(0, s - 1);
      for (int y = ly1; y <= ly2; y++) {
        for (int x = lx1; x <= lx2; x++) {
          final idx = (y * s + x) * 4;
          buf[idx] = r;
          buf[idx + 1] = g;
          buf[idx + 2] = b;
          buf[idx + 3] = 255;
        }
      }
    }

    void drawLine(int x0, int y0, int x1, int y1, int r, int g, int b) {
      final steps = math.max((x1 - x0).abs(), (y1 - y0).abs()).clamp(1, 256);
      for (int i = 0; i <= steps; i++) {
        final x = (x0 + (x1 - x0) * i / steps).round().clamp(0, s - 1);
        final y = (y0 + (y1 - y0) * i / steps).round().clamp(0, s - 1);
        final idx = (y * s + x) * 4;
        buf[idx] = r;
        buf[idx + 1] = g;
        buf[idx + 2] = b;
        buf[idx + 3] = 255;
      }
    }

    // Gym wall & court floor
    final wallY = (cal.corners[0].dy * s).round();
    fillRect(0, 0, s - 1, wallY, 26, 34, 44);
    fillRect(0, wallY, s - 1, s - 1, 18, 86, 56);

    // Court lines from calibration corners
    final c = cal.corners.map((p) => Offset(p.dx * s, p.dy * s)).toList();
    drawLine(c[0].dx.round(), c[0].dy.round(), c[1].dx.round(), c[1].dy.round(), 240, 245, 248);
    drawLine(c[1].dx.round(), c[1].dy.round(), c[2].dx.round(), c[2].dy.round(), 240, 245, 248);
    drawLine(c[2].dx.round(), c[2].dy.round(), c[3].dx.round(), c[3].dy.round(), 240, 245, 248);
    drawLine(c[3].dx.round(), c[3].dy.round(), c[0].dx.round(), c[0].dy.round(), 240, 245, 248);

    // Net line
    final netY = ((c[0].dy + c[3].dy) * 0.48).round();
    drawLine(c[0].dx.round() - 4, netY, c[1].dx.round() + 4, netY, 235, 240, 245);

    // Far Player (Player 2)
    final p2px = (p2x * s).round();
    final p2py = (p2y * s).round();
    fillRect(p2px - 5, p2py - 12, p2px + 5, p2py - 5, 215, 165, 130); // Face
    fillRect(p2px - 7, p2py - 5, p2px + 7, p2py + 7, 50, 140, 240); // Jersey
    fillRect(p2px - 6, p2py + 7, p2px + 6, p2py + 14, 25, 30, 42); // Shorts

    // Near Player (Player 1 - Sahil)
    final p1px = (p1x * s).round();
    final p1py = (p1y * s).round();
    fillRect(p1px - 6, p1py - 17, p1px + 6, p1py - 7, 224, 178, 142); // Face
    fillRect(p1px - 5, p1py - 18, p1px + 5, p1py - 14, 24, 20, 18); // Hair
    fillRect(p1px - 9, p1py - 7, p1px + 9, p1py + 9, 230, 62, 62); // Red Jersey
    fillRect(p1px - 7, p1py + 9, p1px + 7, p1py + 19, 24, 28, 38); // Shorts
    // Racket
    drawLine(p1px + 8, p1py - 3, p1px + 15, p1py - 12, 220, 225, 235);
    fillRect(p1px + 13, p1py - 16, p1px + 19, p1py - 9, 245, 245, 250);

    // Shuttlecock (bright white feathers + amber cork)
    final spx = (sx * s).round();
    final spy = (sy * s).round();
    fillRect(spx - 3, spy - 4, spx + 3, spy + 1, 252, 252, 255);
    fillRect(spx - 2, spy + 1, spx + 2, spy + 3, 245, 185, 50);

    return CourtPulseCnnEngine.chwFromRgbaBytes(buf, s, s);
  }
}

class CourtSimState {
  final Float32List chw128;
  final Offset player1Norm;
  final Offset player2Norm;
  final Offset shuttleNorm;
  final bool isSmashPhase;
  final bool isLandingPhase;
  final int rallyIndex;

  const CourtSimState({
    required this.chw128,
    required this.player1Norm,
    required this.player2Norm,
    required this.shuttleNorm,
    required this.isSmashPhase,
    required this.isLandingPhase,
    required this.rallyIndex,
  });
}
