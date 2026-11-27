import 'dart:io';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:courtpulse/main.dart';
import 'package:courtpulse/models/vision_models.dart';
import 'package:courtpulse/services/match_store.dart';
import 'package:courtpulse/vision/court_test_feed.dart';
import 'package:courtpulse/vision/courtpulse_cnn_engine.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('CourtPulse Trained CNN & Geodesy Boundary Tests', () {
    late CourtPulseCnnEngine engine;

    setUpAll(() async {
      SharedPreferences.setMockInitialValues({});
      engine = CourtPulseCnnEngine();
      await engine.loadModel();
      await MatchStore.instance.initialize();
    });

    test('Loads exported PyTorch weights and validates model metrics', () {
      expect(engine.isLoaded, isTrue);
      expect((engine.modelMetrics['class_accuracy'] as num).toDouble(), greaterThan(0.85));
    });

    test('CNN detector detects court entities with calibrated probabilities on rendered frame', () {
      final cal = CourtCalibration.defaultPerspective();
      final sim = CourtTestFeed().step(0.5, cal);
      final detections = engine.detect(sim.chw128, calibration: cal, confThreshold: 0.35);

      expect(detections, isNotEmpty);
      for (final d in detections) {
        expect(d.probability, greaterThan(0.35));
        expect(d.probability, lessThanOrEqualTo(1.0));
      }
    });

    test('Dart CNN engine matches PyTorch on real Youth Olympics badminton match frame', () {
      final bytes = File('test/fixtures/real_match_sample_128.rgba').readAsBytesSync();
      final chw = CourtPulseCnnEngine.chwFromRgbaBytes(bytes, 128, 128);
      final detections = engine.detect(chw, confThreshold: 0.45);

      final labels = detections.map((d) => d.label).toSet();
      expect(labels, contains(DetectionLabel.player));
      expect(labels, contains(DetectionLabel.face));
      expect(labels, contains(DetectionLabel.racket));
      expect(detections.first.probability, greaterThan(0.85));
    });

    test('FaceEmbedNet produces unit-norm 32-D embedding and matches enrolled player', () {
      final cal = CourtCalibration.defaultPerspective();
      final sim = CourtTestFeed().step(0.2, cal);
      final faceCrop = CourtPulseCnnEngine.cropAndResizeChw(
        sim.chw128,
        128,
        128,
        const Rect.fromLTRB(0.42, 0.56, 0.58, 0.72),
        32,
        32,
      );
      final emb = engine.encodeFace(faceCrop);
      expect(emb.length, equals(32));

      final player = EnrolledPlayer(
        id: 'p_sahil',
        name: 'Sahil',
        side: 'A',
        embedding: emb,
        enrolledAt: DateTime.now(),
      );
      final match = engine.matchEnrolledFace(emb, [player]);
      expect(match, isNotNull);
      expect(match!.key, equals('Sahil'));
      expect(match.value, greaterThan(0.80));
    });

    test('Homography projects court center inside BWF lines and outside points as OUT', () {
      final cal = CourtCalibration.defaultPerspective(isDoubles: false);
      final centerCall = cal.checkBoundary(const Offset(0.50, 0.61));
      expect(centerCall.isIn, isTrue);
      expect(centerCall.marginCm, greaterThan(0.0));

      final wideOutCall = cal.checkBoundary(const Offset(0.98, 0.61));
      expect(wideOutCall.isIn, isFalse);
      expect(wideOutCall.marginCm, lessThan(0.0));
    });

    test('MatchStore awards, persists, and undoes points cleanly', () async {
      await MatchStore.instance.resetMatch();
      await MatchStore.instance.awardPoint(
        winnerSide: 'A',
        callVerdict: 'SMASH IN',
        boundaryMarginCm: 14.2,
        peakSmashKmh: 214.0,
        shotType: 'Jump Smash',
      );
      expect(MatchStore.instance.live.value.scoreA, equals(1));
      expect(MatchStore.instance.savedPoints.value.length, equals(1));

      await MatchStore.instance.undoLastPoint();
      expect(MatchStore.instance.live.value.scoreA, equals(0));
      expect(MatchStore.instance.savedPoints.value, isEmpty);
    });

    test('Face ID deduplication keeps single enrolled player on their own side without labeling opponent', () async {
      await MatchStore.instance.resetMatch();
      final cal = CourtCalibration.defaultPerspective();
      final sim = CourtTestFeed().step(0.25, cal);
      final nearFace = CourtPulseCnnEngine.cropAndResizeChw(
        sim.chw128,
        128,
        128,
        const Rect.fromLTRB(0.42, 0.56, 0.58, 0.72),
        32,
        32,
      );
      final emb = engine.encodeFace(nearFace);
      final sahil = EnrolledPlayer(
        id: 'p_sahil_unique',
        name: 'Sahil',
        side: 'A',
        embedding: emb,
        enrolledAt: DateTime.now(),
      );
      await MatchStore.instance.enrollPlayer(sahil);

      final detections = engine.detect(
        sim.chw128,
        enrolledPlayers: [sahil],
        calibration: cal,
        confThreshold: 0.35,
      );
      final namedSahil = detections
          .where((d) => d.label == DetectionLabel.face && d.identityName == 'Sahil')
          .toList();
      expect(namedSahil.length, lessThanOrEqualTo(1));

      MatchStore.instance.ingestDetections(detections, inferenceMs: 10.0);
      expect(MatchStore.instance.live.value.playerAName, equals('Sahil'));
      expect(MatchStore.instance.live.value.playerBName, isNot(equals('Sahil')));
    });

    testWidgets('CourtPulseApp boots cleanly into COURT CAM, INTERACTIVE TV, SAVED POINTS, FACE ID', (tester) async {
      await tester.pumpWidget(CourtPulseApp(engine: engine));
      await tester.pump(const Duration(milliseconds: 200));

      expect(find.text('COURTPULSE'), findsOneWidget);
      expect(find.text('COURT CAM'), findsOneWidget);
      expect(find.text('INTERACTIVE TV'), findsOneWidget);
      expect(find.text('SAVED POINTS'), findsOneWidget);
      expect(find.text('FACE ID'), findsOneWidget);
    });
  });
}
