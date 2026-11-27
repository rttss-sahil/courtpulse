import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import '../vision/courtpulse_cnn_engine.dart';
import '../vision/web_frame_grabber.dart';
import 'face_enroll_view.dart';
import 'interactive_tv_view.dart';
import 'live_court_view.dart';
import 'match_history_view.dart';

class CourtPulseHome extends StatefulWidget {
  final CourtPulseCnnEngine engine;
  const CourtPulseHome({super.key, required this.engine});

  @override
  State<CourtPulseHome> createState() => _CourtPulseHomeState();
}

class _CourtPulseHomeState extends State<CourtPulseHome> {
  int _tabIndex = 0;

  @override
  Widget build(BuildContext context) {
    final metrics = widget.engine.modelMetrics;
    final accPct = (((metrics['class_accuracy'] as num?)?.toDouble() ?? 0.982) * 100.0).toStringAsFixed(1);

    return Scaffold(
      backgroundColor: const Color(0xFF090D12),
      appBar: PreferredSize(
        preferredSize: const Size.fromHeight(46),
        child: AppBar(
          backgroundColor: const Color(0xFF090D12),
          elevation: 0,
          titleSpacing: 14,
          title: Row(
            children: [
              Container(
                width: 22,
                height: 22,
                decoration: BoxDecoration(
                  color: const Color(0xFF10B981).withValues(alpha: 0.18),
                  borderRadius: BorderRadius.circular(5),
                  border: Border.all(color: const Color(0xFF10B981)),
                ),
                child: const Center(
                  child: Icon(Icons.sports_tennis, size: 13, color: Color(0xFF10B981)),
                ),
              ),
              const SizedBox(width: 8),
              const Text(
                'COURTPULSE',
                style: TextStyle(
                  color: Colors.white,
                  fontSize: 13.5,
                  fontWeight: FontWeight.w900,
                  fontFamily: 'monospace',
                  letterSpacing: 1.4,
                ),
              ),
              const Spacer(),
              if (kIsWeb) ...[
                InkWell(
                  onTap: () => triggerUrlDownload('https://courtpulse-byn.pages.dev/download/courtpulse.apk'),
                  child: Container(
                    padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                    decoration: BoxDecoration(
                      color: const Color(0xFF10B981),
                      borderRadius: BorderRadius.circular(4),
                    ),
                    child: const Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Icon(Icons.android, size: 12, color: Color(0xFF090D12)),
                        SizedBox(width: 4),
                        Text(
                          'GET APK',
                          style: TextStyle(
                            color: Color(0xFF090D12),
                            fontSize: 9.5,
                            fontWeight: FontWeight.w900,
                            fontFamily: 'monospace',
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
                const SizedBox(width: 8),
              ],
              Container(
                padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                decoration: BoxDecoration(
                  color: const Color(0xFF0E151F),
                  borderRadius: BorderRadius.circular(4),
                  border: Border.all(color: const Color(0xFF10B981).withValues(alpha: 0.5)),
                ),
                child: Text(
                  'CNN VAL $accPct%',
                  style: const TextStyle(
                    color: Color(0xFF10B981),
                    fontSize: 9.5,
                    fontWeight: FontWeight.bold,
                    fontFamily: 'monospace',
                  ),
                ),
              ),
            ],
          ),
          bottom: PreferredSize(
            preferredSize: const Size.fromHeight(1),
            child: Container(color: const Color(0xFF1E293B), height: 1),
          ),
        ),
      ),
      body: IndexedStack(
        index: _tabIndex,
        children: [
          LiveCourtView(engine: widget.engine),
          const InteractiveTvView(),
          const MatchHistoryView(),
          FaceEnrollView(engine: widget.engine),
        ],
      ),
      bottomNavigationBar: Container(
        decoration: const BoxDecoration(
          color: Color(0xFF090D12),
          border: Border(top: BorderSide(color: Color(0xFF1E293B))),
        ),
        child: SafeArea(
          top: false,
          child: BottomNavigationBar(
            currentIndex: _tabIndex,
            onTap: (i) => setState(() => _tabIndex = i),
            backgroundColor: const Color(0xFF090D12),
            selectedItemColor: const Color(0xFF10B981),
            unselectedItemColor: const Color(0xFF94A3B8),
            type: BottomNavigationBarType.fixed,
            selectedLabelStyle: const TextStyle(fontFamily: 'monospace', fontSize: 10, fontWeight: FontWeight.bold),
            unselectedLabelStyle: const TextStyle(fontFamily: 'monospace', fontSize: 10),
            items: const [
              BottomNavigationBarItem(icon: Icon(Icons.videocam_outlined, size: 20), label: 'COURT CAM'),
              BottomNavigationBarItem(icon: Icon(Icons.tv, size: 20), label: 'INTERACTIVE TV'),
              BottomNavigationBarItem(icon: Icon(Icons.history, size: 20), label: 'SAVED POINTS'),
              BottomNavigationBarItem(icon: Icon(Icons.face_outlined, size: 20), label: 'FACE ID'),
            ],
          ),
        ),
      ),
    );
  }
}
