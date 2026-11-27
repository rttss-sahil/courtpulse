import 'package:flutter/material.dart';
import '../models/vision_models.dart';
import '../services/match_store.dart';

class MatchHistoryView extends StatefulWidget {
  const MatchHistoryView({super.key});

  @override
  State<MatchHistoryView> createState() => _MatchHistoryViewState();
}

class _MatchHistoryViewState extends State<MatchHistoryView> {
  SavedPointRecord? _selectedPoint;

  @override
  Widget build(BuildContext context) {
    final store = MatchStore.instance;
    return ValueListenableBuilder<List<SavedPointRecord>>(
      valueListenable: store.savedPoints,
      builder: (context, points, _) {
        final active = _selectedPoint ?? (points.isNotEmpty ? points.last : null);
        return Scaffold(
          backgroundColor: const Color(0xFF090D12),
          body: SafeArea(
            child: Padding(
              padding: const EdgeInsets.all(14),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            const Text(
                              'SAVED POINTS & REPLAY ARCHIVE',
                              style: TextStyle(color: Color(0xFF10B981), fontSize: 13, fontWeight: FontWeight.bold, fontFamily: 'monospace'),
                            ),
                            Text(
                              '${points.length} rallies logged locally • tap any point to inspect trajectory',
                              style: const TextStyle(color: Color(0xFF94A3B8), fontSize: 10.5, fontFamily: 'monospace'),
                            ),
                          ],
                        ),
                      ),
                      if (points.isNotEmpty)
                        TextButton.icon(
                          onPressed: () async {
                            await store.resetMatch();
                            setState(() => _selectedPoint = null);
                          },
                          icon: const Icon(Icons.delete_outline, size: 15, color: Color(0xFFEF4444)),
                          label: const Text('RESET MATCH', style: TextStyle(color: Color(0xFFEF4444), fontSize: 10.5, fontFamily: 'monospace')),
                        ),
                    ],
                  ),
                  const SizedBox(height: 12),

                  // Selected Point Trajectory Inspector
                  if (active != null)
                    Container(
                      padding: const EdgeInsets.all(12),
                      margin: const EdgeInsets.only(bottom: 12),
                      decoration: BoxDecoration(
                        color: const Color(0xFF0E151F),
                        borderRadius: BorderRadius.circular(8),
                        border: Border.all(color: const Color(0xFF1E293B)),
                      ),
                      child: Row(
                        children: [
                          SizedBox(
                            width: 84,
                            height: 120,
                            child: CustomPaint(
                              painter: _PointReplayCourtPainter(point: active),
                            ),
                          ),
                          const SizedBox(width: 14),
                          Expanded(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Text(
                                  'POINT #${active.pointNumber} • ${active.scoreA} - ${active.scoreB} (${active.winnerName})',
                                  style: const TextStyle(color: Colors.white, fontSize: 12, fontWeight: FontWeight.bold, fontFamily: 'monospace'),
                                ),
                                const SizedBox(height: 4),
                                Text(
                                  'Call: ${active.callVerdict} (${active.boundaryMarginCm >= 0 ? "+" : ""}${active.boundaryMarginCm.toStringAsFixed(1)} cm from line)',
                                  style: TextStyle(
                                    color: active.callVerdict.contains('OUT') ? const Color(0xFFEF4444) : const Color(0xFF10B981),
                                    fontSize: 11,
                                    fontFamily: 'monospace',
                                  ),
                                ),
                                Text(
                                  'Peak Smash: ${active.peakSmashKmh.toStringAsFixed(0)} km/h • Shots: ${active.rallyShots} • ${active.shotType}',
                                  style: const TextStyle(color: Color(0xFFF59E0B), fontSize: 10.5, fontFamily: 'monospace'),
                                ),
                                const SizedBox(height: 6),
                                Text(
                                  'Coach Cue: ${active.coachingCue}',
                                  style: const TextStyle(color: Color(0xFF94A3B8), fontSize: 10.5, fontFamily: 'monospace'),
                                  maxLines: 2,
                                  overflow: TextOverflow.ellipsis,
                                ),
                              ],
                            ),
                          ),
                        ],
                      ),
                    ),

                  // Points List
                  Expanded(
                    child: points.isEmpty
                        ? const Center(
                            child: Text(
                              'No saved points yet.\nStart a rally on Court Cam or tap +1 to log points.',
                              textAlign: TextAlign.center,
                              style: TextStyle(color: Color(0xFF64748B), fontSize: 12, fontFamily: 'monospace'),
                            ),
                          )
                        : ListView.separated(
                            itemCount: points.length,
                            separatorBuilder: (_, _) => const SizedBox(height: 8),
                            itemBuilder: (context, idx) {
                              final pt = points[points.length - 1 - idx];
                              final selected = active?.pointNumber == pt.pointNumber;
                              final isOut = pt.callVerdict.contains('OUT');
                              return InkWell(
                                onTap: () => setState(() => _selectedPoint = pt),
                                child: Container(
                                  padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
                                  decoration: BoxDecoration(
                                    color: selected ? const Color(0xFF13202E) : const Color(0xFF0E151F),
                                    borderRadius: BorderRadius.circular(6),
                                    border: Border.all(
                                      color: selected ? const Color(0xFF10B981) : const Color(0xFF1E293B),
                                    ),
                                  ),
                                  child: Row(
                                    children: [
                                      Text(
                                        '#${pt.pointNumber.toString().padLeft(2, '0')}',
                                        style: const TextStyle(color: Color(0xFF64748B), fontSize: 11, fontFamily: 'monospace'),
                                      ),
                                      const SizedBox(width: 10),
                                      Expanded(
                                        child: Column(
                                          crossAxisAlignment: CrossAxisAlignment.start,
                                          children: [
                                            Text(
                                              '${pt.winnerName} (${pt.scoreA}-${pt.scoreB}) • ${pt.shotType}',
                                              style: const TextStyle(color: Colors.white, fontSize: 11.5, fontWeight: FontWeight.bold, fontFamily: 'monospace'),
                                            ),
                                            Text(
                                              pt.coachingCue,
                                              style: const TextStyle(color: Color(0xFF94A3B8), fontSize: 10, fontFamily: 'monospace'),
                                              maxLines: 1,
                                              overflow: TextOverflow.ellipsis,
                                            ),
                                          ],
                                        ),
                                      ),
                                      const SizedBox(width: 8),
                                      Column(
                                        crossAxisAlignment: CrossAxisAlignment.end,
                                        children: [
                                          Text(
                                            pt.callVerdict,
                                            style: TextStyle(
                                              color: isOut ? const Color(0xFFEF4444) : const Color(0xFF10B981),
                                              fontSize: 10.5,
                                              fontWeight: FontWeight.w800,
                                              fontFamily: 'monospace',
                                            ),
                                          ),
                                          Text(
                                            '${pt.peakSmashKmh.toStringAsFixed(0)} km/h',
                                            style: const TextStyle(color: Color(0xFFF59E0B), fontSize: 9.5, fontFamily: 'monospace'),
                                          ),
                                        ],
                                      ),
                                    ],
                                  ),
                                ),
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

class _PointReplayCourtPainter extends CustomPainter {
  final SavedPointRecord point;
  _PointReplayCourtPainter({required this.point});

  @override
  void paint(Canvas canvas, Size size) {
    final rect = Rect.fromLTWH(2, 2, size.width - 4, size.height - 4);
    canvas.drawRect(rect, Paint()..color = const Color(0xFF124D35));
    canvas.drawRect(rect, Paint()..color = Colors.white70..style = PaintingStyle.stroke);
    canvas.drawLine(Offset(2, size.height / 2), Offset(size.width - 2, size.height / 2), Paint()..color = const Color(0xFFF59E0B)..strokeWidth = 1.5);

    final lx = 2 + (point.landingCourtMeters.dx / 6.10).clamp(0.0, 1.0) * (size.width - 4);
    final ly = 2 + (point.landingCourtMeters.dy / 13.40).clamp(0.0, 1.0) * (size.height - 4);
    final isOut = point.callVerdict.contains('OUT');
    canvas.drawCircle(
      Offset(lx, ly),
      5.0,
      Paint()..color = isOut ? const Color(0xFFEF4444) : const Color(0xFF10B981),
    );
    canvas.drawCircle(
      Offset(lx, ly),
      8.0,
      Paint()
        ..color = Colors.white
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1.2,
    );
  }

  @override
  bool shouldRepaint(covariant _PointReplayCourtPainter oldDelegate) => oldDelegate.point != point;
}
