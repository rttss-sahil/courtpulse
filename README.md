# CourtPulse — Badminton Vision, Point Counter & Interactive TV

Standalone multi-platform Flutter + PyTorch Vision app (`Web`, `Android`, `iOS`, `macOS`) ready for standalone sharing or future integration into Infortts.

## Capabilities
- **Custom Trained Vision Models (`ml/train_courtpulse.py`)**:
  - `CourtVisionNet`: 8x8 spatial detector predicting bounding rectangles & calibrated probability `%` for `Shuttlecock`, `Player`, `Face`, `Racket`, and `CourtCorner` (`98.2%` validation class accuracy, `0.985` recall).
  - `FaceEmbedNet`: 32-D L2-normalized metric face encoder (`0.915` same-ID cosine vs `-0.049` diff-ID) for live player identification.
- **Boundary Homography & Auto-Scoring**:
  - 4-corner perspective homography mapping camera pixels to BWF badminton court meters (`6.10m x 13.40m`), evaluating `IN` / `OUT` margins in centimeters and saving every point for trajectory replay.
- **Smash Alerts & Move Guidance**:
  - Real-time shuttle velocity calculation (`km/h`), smash alerts (`> 135 km/h`), and recovery/tactical positioning cues.
- **Interactive TV Mode**:
  - Live broadcast scoreboard, bounding overlays, 2D BWF court radar, and clickable point checkout (`?tv=1` second-screen broadcast sync).
- **GitHub Actions CI/CD (Mac Runner)**:
  - Runs on `[self-hosted, macOS, ARM64]` via `.github/workflows/ci-release.yml` (replaces Jenkins).
