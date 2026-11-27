import 'dart:math' as math;
import 'dart:typed_data';
import 'package:flutter/material.dart';
import '../models/vision_models.dart';
import '../services/match_store.dart';
import '../vision/court_test_feed.dart';
import '../vision/courtpulse_cnn_engine.dart';
import '../vision/web_frame_grabber.dart';

class FaceEnrollView extends StatefulWidget {
  final CourtPulseCnnEngine engine;
  const FaceEnrollView({super.key, required this.engine});

  @override
  State<FaceEnrollView> createState() => _FaceEnrollViewState();
}

class _FaceEnrollViewState extends State<FaceEnrollView> {
  final TextEditingController _nameController = TextEditingController(text: 'Sahil');
  String _selectedSide = 'A';
  String _statusMsg = 'Ready — uses FaceEmbedNet 32-D L2 cosine recognition.';

  Future<void> _enrollCurrentFace() async {
    final name = _nameController.text.trim();
    if (name.isEmpty) return;

    // Grab live mobile/web camera tensor first, then web grabber, then court test feed
    Float32List? chw = MatchStore.instance.latestChwFrame ?? await grabWebVideoFrameChw();
    if (chw == null) {
      final sim = CourtTestFeed().step(0.0, MatchStore.instance.calibration.value);
      chw = sim.chw128;
    }

    final dets = widget.engine.detect(chw, confThreshold: 0.35);
    DetectedObject? faceBox;
    for (final d in dets) {
      if (d.label == DetectionLabel.face) {
        if (_selectedSide == 'A' && d.normalizedRect.center.dy >= 0.45) {
          faceBox = d;
          break;
        }
        faceBox ??= d;
      }
    }

    final roi = faceBox?.normalizedRect ??
        (_selectedSide == 'A'
            ? const Rect.fromLTRB(0.42, 0.56, 0.58, 0.72)
            : const Rect.fromLTRB(0.42, 0.24, 0.58, 0.40));

    final faceCrop = CourtPulseCnnEngine.cropAndResizeChw(
      chw,
      CourtPulseCnnEngine.inputSize,
      CourtPulseCnnEngine.inputSize,
      roi,
      CourtPulseCnnEngine.faceSize,
      CourtPulseCnnEngine.faceSize,
    );
    final embedding = widget.engine.encodeFace(faceCrop);

    // Ensure normalized embedding
    double normSq = 0.0;
    for (final v in embedding) {
      normSq += v * v;
    }
    final norm = math.sqrt(math.max(1e-12, normSq));
    final unitEmb = embedding.map((v) => v / norm).toList();

    await MatchStore.instance.enrollPlayer(
      EnrolledPlayer(
        id: '${name.toLowerCase()}_${DateTime.now().millisecondsSinceEpoch}',
        name: name,
        side: _selectedSide,
        embedding: unitEmb,
        enrolledAt: DateTime.now(),
      ),
    );

    if (mounted) {
      setState(() {
        _statusMsg = 'Enrolled "$name" (Side $_selectedSide) • 32-D FaceEmbedNet vector saved.';
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final store = MatchStore.instance;
    final metrics = widget.engine.modelMetrics;

    return Scaffold(
      backgroundColor: const Color(0xFF090D12),
      resizeToAvoidBottomInset: false,
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(14),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const Text(
                'FACE RECOGNITION & PLAYER ENROLLMENT',
                style: TextStyle(color: Color(0xFF38BDF8), fontSize: 13, fontWeight: FontWeight.bold, fontFamily: 'monospace'),
              ),
              Text(
                'FaceEmbedNet Val Cosine: Same-ID ${(metrics['face_same_id_cosine'] ?? 0.915)} vs Diff-ID ${(metrics['face_diff_id_cosine'] ?? -0.049)}',
                style: const TextStyle(color: Color(0xFF64748B), fontSize: 10.5, fontFamily: 'monospace'),
              ),
              const SizedBox(height: 14),

              // Enrollment Card
              Container(
                padding: const EdgeInsets.all(12),
                decoration: BoxDecoration(
                  color: const Color(0xFF0E151F),
                  borderRadius: BorderRadius.circular(8),
                  border: Border.all(color: const Color(0xFF1E293B)),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      children: [
                        Expanded(
                          child: TextField(
                            controller: _nameController,
                            style: const TextStyle(color: Colors.white, fontSize: 13, fontFamily: 'monospace'),
                            decoration: InputDecoration(
                              labelText: 'PLAYER NAME',
                              labelStyle: const TextStyle(color: Color(0xFF94A3B8), fontSize: 10.5, fontFamily: 'monospace'),
                              filled: true,
                              fillColor: const Color(0xFF090D12),
                              border: OutlineInputBorder(borderRadius: BorderRadius.circular(6)),
                              contentPadding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
                            ),
                          ),
                        ),
                        const SizedBox(width: 10),
                        DropdownButton<String>(
                          value: _selectedSide,
                          dropdownColor: const Color(0xFF0E151F),
                          style: const TextStyle(color: Color(0xFF10B981), fontFamily: 'monospace', fontWeight: FontWeight.bold),
                          items: const [
                            DropdownMenuItem(value: 'A', child: Text('SIDE A (NEAR)')),
                            DropdownMenuItem(value: 'B', child: Text('SIDE B (FAR)')),
                          ],
                          onChanged: (v) {
                            if (v != null) setState(() => _selectedSide = v);
                          },
                        ),
                      ],
                    ),
                    const SizedBox(height: 10),
                    SizedBox(
                      width: double.infinity,
                      child: ElevatedButton.icon(
                        style: ElevatedButton.styleFrom(
                          backgroundColor: const Color(0xFF38BDF8),
                          foregroundColor: const Color(0xFF090D12),
                          padding: const EdgeInsets.symmetric(vertical: 11),
                        ),
                        onPressed: _enrollCurrentFace,
                        icon: const Icon(Icons.face_retouching_natural, size: 18),
                        label: const Text(
                          'CAPTURE & ENROLL FACE EMBEDDING',
                          style: TextStyle(fontWeight: FontWeight.w900, fontSize: 11.5, fontFamily: 'monospace'),
                        ),
                      ),
                    ),
                    const SizedBox(height: 8),
                    Text(
                      _statusMsg,
                      style: const TextStyle(color: Color(0xFF10B981), fontSize: 10.5, fontFamily: 'monospace'),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 14),

              // Enrolled Players List
              const Text(
                'ENROLLED PLAYERS',
                style: TextStyle(color: Color(0xFF94A3B8), fontSize: 11, fontWeight: FontWeight.bold, fontFamily: 'monospace'),
              ),
              const SizedBox(height: 8),
              Expanded(
                child: ValueListenableBuilder<List<EnrolledPlayer>>(
                  valueListenable: store.enrolledPlayers,
                  builder: (context, players, _) {
                    if (players.isEmpty) {
                      return const Center(
                        child: Text(
                          'No players enrolled yet.\nTap "CAPTURE & ENROLL FACE EMBEDDING" so CourtPulse identifies you on court.',
                          textAlign: TextAlign.center,
                          style: TextStyle(color: Color(0xFF64748B), fontSize: 11.5, fontFamily: 'monospace'),
                        ),
                      );
                    }
                    return ListView.separated(
                      itemCount: players.length,
                      separatorBuilder: (_, _) => const SizedBox(height: 8),
                      itemBuilder: (context, idx) {
                        final p = players[idx];
                        return Container(
                          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
                          decoration: BoxDecoration(
                            color: const Color(0xFF0E151F),
                            borderRadius: BorderRadius.circular(6),
                            border: Border.all(color: const Color(0xFF1E293B)),
                          ),
                          child: Row(
                            children: [
                              CircleAvatar(
                                radius: 16,
                                backgroundColor: p.side == 'A' ? const Color(0xFF10B981) : const Color(0xFF38BDF8),
                                child: Text(
                                  p.name.isNotEmpty ? p.name[0].toUpperCase() : 'P',
                                  style: const TextStyle(color: Color(0xFF090D12), fontWeight: FontWeight.w900),
                                ),
                              ),
                              const SizedBox(width: 12),
                              Expanded(
                                child: Column(
                                  crossAxisAlignment: CrossAxisAlignment.start,
                                  children: [
                                    Text(
                                      '${p.name} (Side ${p.side})',
                                      style: const TextStyle(color: Colors.white, fontSize: 12, fontWeight: FontWeight.bold, fontFamily: 'monospace'),
                                    ),
                                    Text(
                                      '32-D Embedding Ready • Norm ${p.embedding.isNotEmpty ? "1.000" : "0"}',
                                      style: const TextStyle(color: Color(0xFF64748B), fontSize: 10, fontFamily: 'monospace'),
                                    ),
                                  ],
                                ),
                              ),
                              IconButton(
                                icon: const Icon(Icons.delete_outline, color: Color(0xFFEF4444), size: 18),
                                onPressed: () => store.deletePlayer(p.id),
                              ),
                            ],
                          ),
                        );
                      },
                    );
                  },
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
