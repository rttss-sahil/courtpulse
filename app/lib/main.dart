import 'package:flutter/material.dart';
import 'services/match_store.dart';
import 'ui/courtpulse_home.dart';
import 'ui/interactive_tv_view.dart';
import 'vision/courtpulse_cnn_engine.dart';
import 'vision/web_frame_grabber.dart';

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final engine = CourtPulseCnnEngine();
  await Future.wait([
    engine.loadModel(),
    MatchStore.instance.initialize(),
  ]);
  runApp(CourtPulseApp(engine: engine, launchTvOnly: isTvModeUrl()));
}

class CourtPulseApp extends StatelessWidget {
  final CourtPulseCnnEngine engine;
  final bool launchTvOnly;

  const CourtPulseApp({
    super.key,
    required this.engine,
    this.launchTvOnly = false,
  });

  static const String appVersion = '1.0.0';

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'CourtPulse Badminton Vision',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        brightness: Brightness.dark,
        scaffoldBackgroundColor: const Color(0xFF090D12),
        primaryColor: const Color(0xFF10B981),
        colorScheme: const ColorScheme.dark(
          primary: Color(0xFF10B981),
          secondary: Color(0xFFF59E0B),
          surface: Color(0xFF0E151F),
          error: Color(0xFFEF4444),
        ),
        fontFamily: 'monospace',
      ),
      home: SelectionArea(
        child: launchTvOnly
            ? const InteractiveTvView()
            : CourtPulseHome(engine: engine),
      ),
    );
  }
}
