import 'dart:math' as math;
import 'dart:ui';

enum DetectionLabel {
  shuttlecock('Shuttlecock', Color(0xFFF59E0B)),
  player('Player', Color(0xFF10B981)),
  face('Face', Color(0xFF38BDF8)),
  racket('Racket', Color(0xFFA78BFA)),
  courtCorner('CourtCorner', Color(0xFF84CC16));

  final String displayName;
  final Color color;
  const DetectionLabel(this.displayName, this.color);

  static DetectionLabel fromIndex(int idx) {
    if (idx < 0 || idx >= values.length) return DetectionLabel.shuttlecock;
    return values[idx];
  }
}

class DetectedObject {
  final String id;
  final DetectionLabel label;
  final double probability; // 0.0 .. 1.0
  final Rect normalizedRect; // 0..1 x,y,w,h
  final String? identityName;
  final double? identityConfidence;
  final double? speedKmh;
  final Offset? courtMeters;

  const DetectedObject({
    required this.id,
    required this.label,
    required this.probability,
    required this.normalizedRect,
    this.identityName,
    this.identityConfidence,
    this.speedKmh,
    this.courtMeters,
  });

  String get badgeText {
    final pct = (probability * 100.0).toStringAsFixed(1);
    if (label == DetectionLabel.face && identityName != null) {
      final idPct = ((identityConfidence ?? probability) * 100.0).toStringAsFixed(1);
      return '$identityName $idPct%';
    }
    if (label == DetectionLabel.shuttlecock && speedKmh != null && speedKmh! > 15.0) {
      return '${label.displayName} $pct% • ${speedKmh!.toStringAsFixed(0)} km/h';
    }
    return '${label.displayName} $pct%';
  }
}

class EnrolledPlayer {
  final String id;
  final String name;
  final String side; // 'A' or 'B'
  final List<double> embedding; // 32-D L2 normalized
  final DateTime enrolledAt;
  final int totalSmashes;
  final double peakSmashKmh;
  final int pointsWon;

  const EnrolledPlayer({
    required this.id,
    required this.name,
    required this.side,
    required this.embedding,
    required this.enrolledAt,
    this.totalSmashes = 0,
    this.peakSmashKmh = 0.0,
    this.pointsWon = 0,
  });

  Map<String, dynamic> toJson() => {
        'id': id,
        'name': name,
        'side': side,
        'embedding': embedding,
        'enrolledAt': enrolledAt.toIso8601String(),
        'totalSmashes': totalSmashes,
        'peakSmashKmh': peakSmashKmh,
        'pointsWon': pointsWon,
      };

  factory EnrolledPlayer.fromJson(Map<String, dynamic> json) => EnrolledPlayer(
        id: json['id'] as String,
        name: json['name'] as String,
        side: (json['side'] as String?) ?? 'A',
        embedding: (json['embedding'] as List).map((e) => (e as num).toDouble()).toList(),
        enrolledAt: DateTime.tryParse(json['enrolledAt'] as String? ?? '') ?? DateTime.now(),
        totalSmashes: (json['totalSmashes'] as num?)?.toInt() ?? 0,
        peakSmashKmh: (json['peakSmashKmh'] as num?)?.toDouble() ?? 0.0,
        pointsWon: (json['pointsWon'] as num?)?.toInt() ?? 0,
      );

  EnrolledPlayer copyWith({
    String? name,
    String? side,
    List<double>? embedding,
    int? totalSmashes,
    double? peakSmashKmh,
    int? pointsWon,
  }) =>
      EnrolledPlayer(
        id: id,
        name: name ?? this.name,
        side: side ?? this.side,
        embedding: embedding ?? this.embedding,
        enrolledAt: enrolledAt,
        totalSmashes: totalSmashes ?? this.totalSmashes,
        peakSmashKmh: peakSmashKmh ?? this.peakSmashKmh,
        pointsWon: pointsWon ?? this.pointsWon,
      );
}

class SavedPointRecord {
  final int pointNumber;
  final int scoreA;
  final int scoreB;
  final String winnerSide; // 'A' or 'B'
  final String winnerName;
  final String callVerdict; // 'IN', 'OUT', 'SMASH WINNER', 'NET FAULT'
  final double boundaryMarginCm; // positive = inside by X cm, negative = outside by |X| cm
  final double peakSmashKmh;
  final int rallyShots;
  final String shotType;
  final String coachingCue;
  final Offset landingCourtMeters; // [0..6.1, 0..13.4]
  final List<Offset> trajectoryNormalized;
  final DateTime timestamp;

  const SavedPointRecord({
    required this.pointNumber,
    required this.scoreA,
    required this.scoreB,
    required this.winnerSide,
    required this.winnerName,
    required this.callVerdict,
    required this.boundaryMarginCm,
    required this.peakSmashKmh,
    required this.rallyShots,
    required this.shotType,
    required this.coachingCue,
    required this.landingCourtMeters,
    required this.trajectoryNormalized,
    required this.timestamp,
  });

  Map<String, dynamic> toJson() => {
        'pointNumber': pointNumber,
        'scoreA': scoreA,
        'scoreB': scoreB,
        'winnerSide': winnerSide,
        'winnerName': winnerName,
        'callVerdict': callVerdict,
        'boundaryMarginCm': boundaryMarginCm,
        'peakSmashKmh': peakSmashKmh,
        'rallyShots': rallyShots,
        'shotType': shotType,
        'coachingCue': coachingCue,
        'landingX': landingCourtMeters.dx,
        'landingY': landingCourtMeters.dy,
        'trajectory': trajectoryNormalized.map((o) => [o.dx, o.dy]).toList(),
        'timestamp': timestamp.toIso8601String(),
      };

  factory SavedPointRecord.fromJson(Map<String, dynamic> json) => SavedPointRecord(
        pointNumber: (json['pointNumber'] as num).toInt(),
        scoreA: (json['scoreA'] as num).toInt(),
        scoreB: (json['scoreB'] as num).toInt(),
        winnerSide: json['winnerSide'] as String,
        winnerName: json['winnerName'] as String,
        callVerdict: json['callVerdict'] as String,
        boundaryMarginCm: (json['boundaryMarginCm'] as num).toDouble(),
        peakSmashKmh: (json['peakSmashKmh'] as num).toDouble(),
        rallyShots: (json['rallyShots'] as num).toInt(),
        shotType: json['shotType'] as String,
        coachingCue: json['coachingCue'] as String,
        landingCourtMeters: Offset(
          (json['landingX'] as num).toDouble(),
          (json['landingY'] as num).toDouble(),
        ),
        trajectoryNormalized: (json['trajectory'] as List? ?? [])
            .map((p) => Offset((p[0] as num).toDouble(), (p[1] as num).toDouble()))
            .toList(),
        timestamp: DateTime.tryParse(json['timestamp'] as String? ?? '') ?? DateTime.now(),
      );
}

/// BWF Standard Badminton Court Calibration & 2D Projective Homography
/// Court dimensions:
///   Length: 13.40 m (y in [0, 13.40], net at y = 6.70 m)
///   Doubles Width: 6.10 m (x in [0, 6.10])
///   Singles Width: 5.18 m (x in [0.46, 5.64])
class CourtCalibration {
  static const double courtLengthM = 13.40;
  static const double doublesWidthM = 6.10;
  static const double singlesInsetM = 0.46;

  /// Normalized camera corners: [TL, TR, BR, BL]
  final List<Offset> corners;
  final bool isDoubles;

  const CourtCalibration({
    required this.corners,
    this.isDoubles = false,
  });

  factory CourtCalibration.defaultPerspective({bool isDoubles = false}) => CourtCalibration(
        corners: const [
          Offset(0.20, 0.30), // TL
          Offset(0.80, 0.30), // TR
          Offset(0.94, 0.92), // BR
          Offset(0.06, 0.92), // BL
        ],
        isDoubles: isDoubles,
      );

  CourtCalibration copyWith({List<Offset>? corners, bool? isDoubles}) => CourtCalibration(
        corners: corners ?? this.corners,
        isDoubles: isDoubles ?? this.isDoubles,
      );

  /// Solves 3x3 projective homography from normalized image (x, y) -> court meters (u, v)
  List<double>? _computeHomographyMatrix() {
    if (corners.length != 4) return null;
    final dst = [
      const Offset(0.0, 0.0),
      const Offset(doublesWidthM, 0.0),
      const Offset(doublesWidthM, courtLengthM),
      const Offset(0.0, courtLengthM),
    ];

    // 8x8 linear system A * h = b via Gaussian elimination
    final a = List.generate(8, (_) => List<double>.filled(9, 0.0));
    for (int i = 0; i < 4; i++) {
      final sx = corners[i].dx;
      final sy = corners[i].dy;
      final dx = dst[i].dx;
      final dy = dst[i].dy;

      a[2 * i][0] = sx;
      a[2 * i][1] = sy;
      a[2 * i][2] = 1.0;
      a[2 * i][6] = -dx * sx;
      a[2 * i][7] = -dx * sy;
      a[2 * i][8] = dx;

      a[2 * i + 1][3] = sx;
      a[2 * i + 1][4] = sy;
      a[2 * i + 1][5] = 1.0;
      a[2 * i + 1][6] = -dy * sx;
      a[2 * i + 1][7] = -dy * sy;
      a[2 * i + 1][8] = dy;
    }

    for (int col = 0; col < 8; col++) {
      int pivot = col;
      for (int row = col + 1; row < 8; row++) {
        if (a[row][col].abs() > a[pivot][col].abs()) pivot = row;
      }
      if (a[pivot][col].abs() < 1e-10) return null;
      final tmp = a[col];
      a[col] = a[pivot];
      a[pivot] = tmp;

      final div = a[col][col];
      for (int j = col; j < 9; j++) {
        a[col][j] /= div;
      }
      for (int row = 0; row < 8; row++) {
        if (row == col) continue;
        final factor = a[row][col];
        for (int j = col; j < 9; j++) {
          a[row][j] -= factor * a[col][j];
        }
      }
    }

    return [
      a[0][8], a[1][8], a[2][8],
      a[3][8], a[4][8], a[5][8],
      a[6][8], a[7][8], 1.0,
    ];
  }

  /// Projects normalized camera pixel (nx, ny) to court meters (u, v)
  Offset? projectToCourtMeters(Offset normalizedPoint) {
    final h = _computeHomographyMatrix();
    if (h == null) return null;
    final x = normalizedPoint.dx;
    final y = normalizedPoint.dy;
    final w = h[6] * x + h[7] * y + h[8];
    if (w.abs() < 1e-6) return null;
    final u = (h[0] * x + h[1] * y + h[2]) / w;
    final v = (h[3] * x + h[4] * y + h[5]) / w;
    return Offset(u, v);
  }

  /// Evaluates BWF boundary IN/OUT verdict and exact margin in centimeters.
  /// Positive margin = inside court; Negative margin = outside court.
  BoundaryCallResult checkBoundary(Offset normalizedPoint) {
    final m = projectToCourtMeters(normalizedPoint);
    if (m == null) {
      return const BoundaryCallResult(isIn: true, marginCm: 0.0, courtPos: Offset(3.05, 6.7));
    }
    final minX = isDoubles ? 0.0 : singlesInsetM;
    final maxX = isDoubles ? doublesWidthM : (doublesWidthM - singlesInsetM);
    const minY = 0.0;
    const maxY = courtLengthM;

    final dxMin = m.dx - minX;
    final dxMax = maxX - m.dx;
    final dyMin = m.dy - minY;
    final dyMax = maxY - m.dy;

    final minMarginM = [dxMin, dxMax, dyMin, dyMax].reduce(math.min);
    return BoundaryCallResult(
      isIn: minMarginM >= 0.0,
      marginCm: minMarginM * 100.0,
      courtPos: m,
    );
  }
}

class BoundaryCallResult {
  final bool isIn;
  final double marginCm;
  final Offset courtPos;

  const BoundaryCallResult({
    required this.isIn,
    required this.marginCm,
    required this.courtPos,
  });
}
