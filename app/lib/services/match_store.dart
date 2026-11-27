import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:shared_preferences/shared_preferences.dart';
import '../models/vision_models.dart';
import '../vision/web_frame_grabber.dart';

class LiveMatchSnapshot {
  final int scoreA;
  final int scoreB;
  final String playerAName;
  final String playerBName;
  final String servingSide; // 'A' or 'B'
  final bool isDoubles;
  final List<DetectedObject> detections;
  final List<Offset> shuttleTrail;
  final double currentShuttleKmh;
  final double peakSmashKmh;
  final int smashCountA;
  final int smashCountB;
  final String lastCallVerdict;
  final double lastMarginCm;
  final String activeGuidance;
  final DateTime? lastSmashAlertAt;
  final double inferenceMs;

  const LiveMatchSnapshot({
    this.scoreA = 0,
    this.scoreB = 0,
    this.playerAName = 'Player A',
    this.playerBName = 'Opponent',
    this.servingSide = 'A',
    this.isDoubles = false,
    this.detections = const [],
    this.shuttleTrail = const [],
    this.currentShuttleKmh = 0.0,
    this.peakSmashKmh = 0.0,
    this.smashCountA = 0,
    this.smashCountB = 0,
    this.lastCallVerdict = 'READY',
    this.lastMarginCm = 0.0,
    this.activeGuidance = 'Place camera behind court baseline & verify 4 court corners.',
    this.lastSmashAlertAt,
    this.inferenceMs = 0.0,
  });

  LiveMatchSnapshot copyWith({
    int? scoreA,
    int? scoreB,
    String? playerAName,
    String? playerBName,
    String? servingSide,
    bool? isDoubles,
    List<DetectedObject>? detections,
    List<Offset>? shuttleTrail,
    double? currentShuttleKmh,
    double? peakSmashKmh,
    int? smashCountA,
    int? smashCountB,
    String? lastCallVerdict,
    double? lastMarginCm,
    String? activeGuidance,
    DateTime? lastSmashAlertAt,
    double? inferenceMs,
  }) =>
      LiveMatchSnapshot(
        scoreA: scoreA ?? this.scoreA,
        scoreB: scoreB ?? this.scoreB,
        playerAName: playerAName ?? this.playerAName,
        playerBName: playerBName ?? this.playerBName,
        servingSide: servingSide ?? this.servingSide,
        isDoubles: isDoubles ?? this.isDoubles,
        detections: detections ?? this.detections,
        shuttleTrail: shuttleTrail ?? this.shuttleTrail,
        currentShuttleKmh: currentShuttleKmh ?? this.currentShuttleKmh,
        peakSmashKmh: peakSmashKmh ?? this.peakSmashKmh,
        smashCountA: smashCountA ?? this.smashCountA,
        smashCountB: smashCountB ?? this.smashCountB,
        lastCallVerdict: lastCallVerdict ?? this.lastCallVerdict,
        lastMarginCm: lastMarginCm ?? this.lastMarginCm,
        activeGuidance: activeGuidance ?? this.activeGuidance,
        lastSmashAlertAt: lastSmashAlertAt ?? this.lastSmashAlertAt,
        inferenceMs: inferenceMs ?? this.inferenceMs,
      );

  Map<String, dynamic> toBroadcastJson() => {
        'scoreA': scoreA,
        'scoreB': scoreB,
        'playerAName': playerAName,
        'playerBName': playerBName,
        'servingSide': servingSide,
        'isDoubles': isDoubles,
        'currentShuttleKmh': currentShuttleKmh,
        'peakSmashKmh': peakSmashKmh,
        'smashCountA': smashCountA,
        'smashCountB': smashCountB,
        'lastCallVerdict': lastCallVerdict,
        'lastMarginCm': lastMarginCm,
        'activeGuidance': activeGuidance,
        'inferenceMs': inferenceMs,
        'detections': detections
            .map((d) => {
                  'label': d.label.index,
                  'prob': d.probability,
                  'l': d.normalizedRect.left,
                  't': d.normalizedRect.top,
                  'r': d.normalizedRect.right,
                  'b': d.normalizedRect.bottom,
                  'id': d.identityName,
                  'idProb': d.identityConfidence,
                  'kmh': d.speedKmh,
                })
            .toList(),
        'trail': shuttleTrail.map((o) => [o.dx, o.dy]).toList(),
      };

  factory LiveMatchSnapshot.fromBroadcastJson(Map<String, dynamic> json) {
    final dets = (json['detections'] as List? ?? []).map((raw) {
      final m = raw as Map<String, dynamic>;
      final lbl = DetectionLabel.fromIndex((m['label'] as num).toInt());
      return DetectedObject(
        id: '${lbl.name}_tv',
        label: lbl,
        probability: (m['prob'] as num).toDouble(),
        normalizedRect: Rect.fromLTRB(
          (m['l'] as num).toDouble(),
          (m['t'] as num).toDouble(),
          (m['r'] as num).toDouble(),
          (m['b'] as num).toDouble(),
        ),
        identityName: m['id'] as String?,
        identityConfidence: (m['idProb'] as num?)?.toDouble(),
        speedKmh: (m['kmh'] as num?)?.toDouble(),
      );
    }).toList();

    final trail = (json['trail'] as List? ?? [])
        .map((p) => Offset((p[0] as num).toDouble(), (p[1] as num).toDouble()))
        .toList();

    return LiveMatchSnapshot(
      scoreA: (json['scoreA'] as num?)?.toInt() ?? 0,
      scoreB: (json['scoreB'] as num?)?.toInt() ?? 0,
      playerAName: (json['playerAName'] as String?) ?? 'Player A',
      playerBName: (json['playerBName'] as String?) ?? 'Opponent',
      servingSide: (json['servingSide'] as String?) ?? 'A',
      isDoubles: (json['isDoubles'] as bool?) ?? false,
      detections: dets,
      shuttleTrail: trail,
      currentShuttleKmh: (json['currentShuttleKmh'] as num?)?.toDouble() ?? 0.0,
      peakSmashKmh: (json['peakSmashKmh'] as num?)?.toDouble() ?? 0.0,
      smashCountA: (json['smashCountA'] as num?)?.toInt() ?? 0,
      smashCountB: (json['smashCountB'] as num?)?.toInt() ?? 0,
      lastCallVerdict: (json['lastCallVerdict'] as String?) ?? 'LIVE TV',
      lastMarginCm: (json['lastMarginCm'] as num?)?.toDouble() ?? 0.0,
      activeGuidance: (json['activeGuidance'] as String?) ?? '',
      inferenceMs: (json['inferenceMs'] as num?)?.toDouble() ?? 0.0,
    );
  }
}

class MatchStore {
  static final MatchStore instance = MatchStore._internal();
  MatchStore._internal();

  static const String _prefPlayers = 'courtpulse_enrolled_players_v1';
  static const String _prefPoints = 'courtpulse_saved_points_v1';
  static const String _prefCal = 'courtpulse_court_calibration_v1';

  final ValueNotifier<LiveMatchSnapshot> live = ValueNotifier(const LiveMatchSnapshot());
  final ValueNotifier<List<EnrolledPlayer>> enrolledPlayers = ValueNotifier([]);
  final ValueNotifier<List<SavedPointRecord>> savedPoints = ValueNotifier([]);
  final ValueNotifier<CourtCalibration> calibration = ValueNotifier(CourtCalibration.defaultPerspective());

  // Latest camera/feed CHW tensor so FaceEnrollView works across mobile + web
  Float32List? latestChwFrame;
  void setLatestChwFrame(Float32List chw) {
    latestChwFrame = chw;
  }

  void clearSimulatedState() {
    _trailNorm.clear();
    _prevShuttleCourtM = null;
    _prevShuttleTime = null;
    _rallyPeakKmh = 0.0;
    _rallyShots = 0;
    _stationaryFrames = 0;
    live.value = live.value.copyWith(
      detections: [],
      shuttleTrail: [],
      currentShuttleKmh: 0.0,
      peakSmashKmh: 0.0,
      lastCallVerdict: 'LIVE READY',
      activeGuidance: 'Live camera active — track players, racket, face and shuttlecock.',
      lastSmashAlertAt: null,
    );
  }

  // Temporal shuttle state for physics & rally auto-scoring
  Offset? _prevShuttleCourtM;
  DateTime? _prevShuttleTime;
  final List<Offset> _trailNorm = [];
  double _rallyPeakKmh = 0.0;
  int _rallyShots = 0;
  int _stationaryFrames = 0;
  DateTime _lastPointAwardAt = DateTime.fromMillisecondsSinceEpoch(0);
  int _lastProcessedSimRally = -1;

  Future<void> initialize() async {
    final prefs = await SharedPreferences.getInstance();

    final rawPlayers = prefs.getString(_prefPlayers);
    if (rawPlayers != null) {
      try {
        final list = (jsonDecode(rawPlayers) as List)
            .map((e) => EnrolledPlayer.fromJson(Map<String, dynamic>.from(e as Map)))
            .toList();
        enrolledPlayers.value = list;
        _syncRecognizedNames();
      } catch (_) {}
    }

    final rawPoints = prefs.getString(_prefPoints);
    if (rawPoints != null) {
      try {
        final list = (jsonDecode(rawPoints) as List)
            .map((e) => SavedPointRecord.fromJson(Map<String, dynamic>.from(e as Map)))
            .toList();
        savedPoints.value = list;
        if (list.isNotEmpty) {
          live.value = live.value.copyWith(
            scoreA: list.last.scoreA,
            scoreB: list.last.scoreB,
          );
        }
      } catch (_) {}
    }

    final rawCal = prefs.getString(_prefCal);
    if (rawCal != null) {
      try {
        final m = jsonDecode(rawCal) as Map<String, dynamic>;
        final pts = (m['corners'] as List)
            .map((p) => Offset((p[0] as num).toDouble(), (p[1] as num).toDouble()))
            .toList();
        if (pts.length == 4) {
          calibration.value = CourtCalibration(
            corners: pts,
            isDoubles: (m['isDoubles'] as bool?) ?? false,
          );
          live.value = live.value.copyWith(isDoubles: calibration.value.isDoubles);
        }
      } catch (_) {}
    }
  }

  Future<void> saveCalibration(CourtCalibration cal) async {
    calibration.value = cal;
    live.value = live.value.copyWith(isDoubles: cal.isDoubles);
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(
      _prefCal,
      jsonEncode({
        'corners': cal.corners.map((o) => [o.dx, o.dy]).toList(),
        'isDoubles': cal.isDoubles,
      }),
    );
  }

  Future<void> enrollPlayer(EnrolledPlayer player) async {
    final list = List<EnrolledPlayer>.from(enrolledPlayers.value)
      ..removeWhere((p) => p.name.toLowerCase() == player.name.toLowerCase())
      ..add(player);
    enrolledPlayers.value = list;
    _syncRecognizedNames();
    await _persistPlayers();
  }

  Future<void> deletePlayer(String id) async {
    final list = List<EnrolledPlayer>.from(enrolledPlayers.value)..removeWhere((p) => p.id == id);
    enrolledPlayers.value = list;
    _syncRecognizedNames();
    await _persistPlayers();
  }

  void _syncRecognizedNames() {
    String nameA = 'Player A';
    String nameB = 'Opponent';
    for (final p in enrolledPlayers.value) {
      if (p.side == 'A') nameA = p.name;
      if (p.side == 'B') nameB = p.name;
    }
    if (nameB.toLowerCase() == nameA.toLowerCase()) {
      nameB = 'Opponent';
    }
    live.value = live.value.copyWith(playerAName: nameA, playerBName: nameB);
  }

  /// Processes live CNN frame detections -> updates velocities, face identities,
  /// smash alerts, boundary IN/OUT check, move guidance, and auto-scores rallies.
  void ingestDetections(
    List<DetectedObject> rawDetections, {
    required double inferenceMs,
    int? simRallyIndex,
    bool simLandingPhase = false,
  }) {
    final now = DateTime.now();
    final cal = calibration.value;
    String pA = live.value.playerAName;
    String pB = live.value.playerBName;

    // 1. Update active player identity from recognized faces without colliding A & B
    double bestAConf = -1.0;
    double bestBConf = -1.0;
    for (final det in rawDetections) {
      if (det.label == DetectionLabel.face &&
          det.identityName != null &&
          det.identityName != 'Unknown Player') {
        final conf = det.identityConfidence ?? det.probability;
        if (det.normalizedRect.center.dy >= 0.5) {
          if (conf > bestAConf) {
            bestAConf = conf;
            pA = det.identityName!;
          }
        } else {
          if (conf > bestBConf && det.identityName!.toLowerCase() != pA.toLowerCase()) {
            bestBConf = conf;
            pB = det.identityName!;
          }
        }
      }
    }
    if (pB.toLowerCase() == pA.toLowerCase()) {
      pB = 'Opponent';
    }

    // 2. Analyze shuttlecock kinematics & smash velocity
    DetectedObject? shuttle;
    for (final det in rawDetections) {
      if (det.label == DetectionLabel.shuttlecock) {
        if (shuttle == null || det.probability > shuttle.probability) shuttle = det;
      }
    }

    double speedKmh = live.value.currentShuttleKmh * 0.7;
    String guidance = live.value.activeGuidance;
    double peakSmash = live.value.peakSmashKmh;
    int smashesA = live.value.smashCountA;
    int smashesB = live.value.smashCountB;
    DateTime? smashAt = live.value.lastSmashAlertAt;
    String verdict = live.value.lastCallVerdict;
    double marginCm = live.value.lastMarginCm;

    // Decay trail and speed if no shuttlecock in current live camera frame
    if (simRallyIndex == null && shuttle == null) {
      if (_trailNorm.isNotEmpty) _trailNorm.removeAt(0);
      speedKmh = 0.0;
    }

    final enriched = <DetectedObject>[];
    for (final det in rawDetections) {
      if (det == shuttle) {
        final center = det.normalizedRect.center;
        _trailNorm.add(center);
        if (_trailNorm.length > 24) _trailNorm.removeAt(0);

        final courtM = cal.projectToCourtMeters(center);
        if (courtM != null && _prevShuttleCourtM != null && _prevShuttleTime != null) {
          final dtSec = now.difference(_prevShuttleTime!).inMilliseconds / 1000.0;
          if (dtSec > 0.02 && dtSec < 1.0) {
            final distM = (courtM - _prevShuttleCourtM!).distance;
            final instKmh = (distM / dtSec) * 3.6;
            // Realistic clamp for camera perspective noise vs actual smash speeds
            speedKmh = instKmh.clamp(0.0, 380.0);

            if (distM < 0.12) {
              _stationaryFrames++;
            } else {
              _stationaryFrames = 0;
              _rallyShots++;
            }

            if (speedKmh > 135.0) {
              if (speedKmh > _rallyPeakKmh) _rallyPeakKmh = speedKmh;
              if (speedKmh > peakSmash) peakSmash = speedKmh;
              smashAt = now;
              if (center.dy > 0.52) {
                smashesA++;
                guidance = '$pA smash ${speedKmh.toStringAsFixed(0)} km/h! Follow up at net for weak block.';
              } else {
                smashesB++;
                guidance = 'Heavy smash incoming (${speedKmh.toStringAsFixed(0)} km/h) — widen stance & block mid-court.';
              }
            }
          }
        }
        _prevShuttleCourtM = courtM;
        _prevShuttleTime = now;

        enriched.add(DetectedObject(
          id: det.id,
          label: det.label,
          probability: det.probability,
          normalizedRect: det.normalizedRect,
          speedKmh: speedKmh,
          courtMeters: courtM,
        ));
      } else {
        enriched.add(det);
      }
    }

    // 3. Evaluate near-player positioning guidance
    for (final det in rawDetections) {
      if (det.label == DetectionLabel.player && det.normalizedRect.center.dy > 0.55) {
        final posM = cal.projectToCourtMeters(Offset(det.normalizedRect.center.dx, det.normalizedRect.bottom));
        if (posM != null && speedKmh < 120.0) {
          final dxCenter = posM.dx - (CourtCalibration.doublesWidthM / 2.0);
          if (dxCenter.abs() > 1.25) {
            final dir = dxCenter > 0 ? 'left' : 'right';
            guidance = '$pA wide by ${dxCenter.abs().toStringAsFixed(1)}m — recover $dir toward T-center.';
          } else if (posM.dy > 11.4) {
            guidance = '$pA deep on backline — step 0.8m forward after clear.';
          }
        }
      }
    }

    // 4. Auto boundary & rally point completion detection
    final canAwardCooldown = now.difference(_lastPointAwardAt).inSeconds >= 3;
    final bool simEnded = simLandingPhase && simRallyIndex != null && simRallyIndex != _lastProcessedSimRally;
    final bool liveStationaryLanding = (simRallyIndex == null) && _stationaryFrames >= 6 && _rallyShots >= 2;

    if (canAwardCooldown && shuttle != null && (simEnded || liveStationaryLanding)) {
      if (simRallyIndex != null) _lastProcessedSimRally = simRallyIndex;
      final landingPt = shuttle.normalizedRect.center;
      final call = cal.checkBoundary(landingPt);
      verdict = call.isIn ? 'IN' : 'OUT';
      marginCm = call.marginCm;

      // Determine which half of court the shuttle landed in (y < 6.70m = Opponent side B)
      final landedInFarHalf = call.courtPos.dy < (CourtCalibration.courtLengthM / 2.0);
      final String winnerSide;
      if (call.isIn) {
        winnerSide = landedInFarHalf ? 'A' : 'B';
      } else {
        // Shot went OUT -> opposite side wins point
        winnerSide = landedInFarHalf ? 'B' : 'A';
      }

      awardPoint(
        winnerSide: winnerSide,
        callVerdict: _rallyPeakKmh > 135 && call.isIn ? 'SMASH IN' : verdict,
        boundaryMarginCm: marginCm,
        peakSmashKmh: _rallyPeakKmh,
        rallyShots: math.max(1, _rallyShots),
        shotType: _rallyPeakKmh > 135 ? 'Jump Smash' : (call.isIn ? 'Line Placement' : 'Line Out'),
        coachingCue: guidance,
        landingCourtMeters: call.courtPos,
      );
      _stationaryFrames = 0;
      _rallyPeakKmh = 0.0;
      _rallyShots = 0;
    }

    final updated = live.value.copyWith(
      playerAName: pA,
      playerBName: pB,
      detections: enriched,
      shuttleTrail: List<Offset>.from(_trailNorm),
      currentShuttleKmh: speedKmh,
      peakSmashKmh: peakSmash,
      smashCountA: smashesA,
      smashCountB: smashesB,
      lastCallVerdict: verdict,
      lastMarginCm: marginCm,
      activeGuidance: guidance,
      lastSmashAlertAt: smashAt,
      inferenceMs: inferenceMs,
    );
    live.value = updated;
    broadcastTvStateJson(jsonEncode(updated.toBroadcastJson()));
  }

  /// Awards a point (auto or manual override) and saves full record to history
  Future<void> awardPoint({
    required String winnerSide,
    String callVerdict = 'POINT',
    double boundaryMarginCm = 12.0,
    double? peakSmashKmh,
    int? rallyShots,
    String shotType = 'Rally Winner',
    String? coachingCue,
    Offset landingCourtMeters = const Offset(3.05, 3.2),
  }) async {
    _lastPointAwardAt = DateTime.now();
    final cur = live.value;
    final newA = winnerSide == 'A' ? cur.scoreA + 1 : cur.scoreA;
    final newB = winnerSide == 'B' ? cur.scoreB + 1 : cur.scoreB;
    final winnerName = winnerSide == 'A' ? cur.playerAName : cur.playerBName;
    final smash = peakSmashKmh ?? cur.peakSmashKmh;

    final rec = SavedPointRecord(
      pointNumber: savedPoints.value.length + 1,
      scoreA: newA,
      scoreB: newB,
      winnerSide: winnerSide,
      winnerName: winnerName,
      callVerdict: callVerdict,
      boundaryMarginCm: boundaryMarginCm,
      peakSmashKmh: smash,
      rallyShots: rallyShots ?? math.max(2, _rallyShots),
      shotType: shotType,
      coachingCue: coachingCue ?? cur.activeGuidance,
      landingCourtMeters: landingCourtMeters,
      trajectoryNormalized: List<Offset>.from(_trailNorm),
      timestamp: DateTime.now(),
    );

    final updatedPoints = List<SavedPointRecord>.from(savedPoints.value)..add(rec);
    savedPoints.value = updatedPoints;

    live.value = cur.copyWith(
      scoreA: newA,
      scoreB: newB,
      servingSide: winnerSide,
      lastCallVerdict: callVerdict,
      lastMarginCm: boundaryMarginCm,
    );

    _trailNorm.clear();
    await _persistPoints();
    broadcastTvStateJson(jsonEncode(live.value.toBroadcastJson()));
  }

  Future<void> undoLastPoint() async {
    if (savedPoints.value.isEmpty) return;
    final list = List<SavedPointRecord>.from(savedPoints.value)..removeLast();
    savedPoints.value = list;
    final prevA = list.isEmpty ? 0 : list.last.scoreA;
    final prevB = list.isEmpty ? 0 : list.last.scoreB;
    live.value = live.value.copyWith(scoreA: prevA, scoreB: prevB, lastCallVerdict: 'UNDO');
    await _persistPoints();
  }

  Future<void> resetMatch() async {
    savedPoints.value = [];
    _trailNorm.clear();
    _rallyPeakKmh = 0.0;
    _rallyShots = 0;
    live.value = live.value.copyWith(
      scoreA: 0,
      scoreB: 0,
      servingSide: 'A',
      peakSmashKmh: 0.0,
      smashCountA: 0,
      smashCountB: 0,
      lastCallVerdict: 'READY',
      lastMarginCm: 0.0,
    );
    await _persistPoints();
  }

  Future<void> _persistPlayers() async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(_prefPlayers, jsonEncode(enrolledPlayers.value.map((e) => e.toJson()).toList()));
  }

  Future<void> _persistPoints() async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(_prefPoints, jsonEncode(savedPoints.value.map((e) => e.toJson()).toList()));
  }
}
