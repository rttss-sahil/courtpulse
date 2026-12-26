# CourtPulse — Badminton Vision, Point Counter & Interactive TV

<!-- github-badges:start -->
[![Stars](https://img.shields.io/github/stars/rttss-sahil/courtpulse?style=flat-square&logo=github)](https://github.com/rttss-sahil/courtpulse/stargazers) [![Forks](https://img.shields.io/github/forks/rttss-sahil/courtpulse?style=flat-square&logo=github)](https://github.com/rttss-sahil/courtpulse/network/members) [![Watchers](https://img.shields.io/github/watchers/rttss-sahil/courtpulse?style=flat-square&logo=github)](https://github.com/rttss-sahil/courtpulse/watchers) [![Issues](https://img.shields.io/github/issues/rttss-sahil/courtpulse?style=flat-square)](https://github.com/rttss-sahil/courtpulse/issues) [![Pull Requests](https://img.shields.io/github/issues-pr/rttss-sahil/courtpulse?style=flat-square)](https://github.com/rttss-sahil/courtpulse/pulls) [![Contributors](https://img.shields.io/github/contributors/rttss-sahil/courtpulse?style=flat-square)](https://github.com/rttss-sahil/courtpulse/graphs/contributors)

[![Last Commit](https://img.shields.io/github/last-commit/rttss-sahil/courtpulse?style=flat-square)](https://github.com/rttss-sahil/courtpulse/commits) [![Commit Activity](https://img.shields.io/github/commit-activity/m/rttss-sahil/courtpulse?style=flat-square)](https://github.com/rttss-sahil/courtpulse/pulse) [![Top Language](https://img.shields.io/github/languages/top/rttss-sahil/courtpulse?style=flat-square)](https://github.com/rttss-sahil/courtpulse) [![Repo Size](https://img.shields.io/github/repo-size/rttss-sahil/courtpulse?style=flat-square)](https://github.com/rttss-sahil/courtpulse) [![License](https://img.shields.io/github/license/rttss-sahil/courtpulse?style=flat-square)](https://github.com/rttss-sahil/courtpulse) [![Release](https://img.shields.io/github/v/release/rttss-sahil/courtpulse?include_prereleases&style=flat-square)](https://github.com/rttss-sahil/courtpulse/releases) [![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg?style=flat-square)](https://github.com/rttss-sahil/courtpulse/pulls)

[![CI: Ci Release](https://github.com/rttss-sahil/courtpulse/actions/workflows/ci-release.yml/badge.svg)](https://github.com/rttss-sahil/courtpulse/actions/workflows/ci-release.yml)
<!-- github-badges:end -->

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

<!-- github-insights:start -->

---

## Star History

<a href="https://star-history.com/#rttss-sahil/courtpulse&Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=rttss-sahil/courtpulse&type=Date&theme=dark" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=rttss-sahil/courtpulse&type=Date" />
    <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=rttss-sahil/courtpulse&type=Date" />
  </picture>
</a>

## Contributors & Activity

<a href="https://github.com/rttss-sahil/courtpulse/graphs/contributors">
  <img alt="Contributors" src="https://contrib.rocks/image?repo=rttss-sahil/courtpulse" />
</a>

- [Pulse & Summary](https://github.com/rttss-sahil/courtpulse/pulse) · [Commit Activity](https://github.com/rttss-sahil/courtpulse/graphs/commit-activity) · [Contributors Graph](https://github.com/rttss-sahil/courtpulse/graphs/contributors) · [Network Graph](https://github.com/rttss-sahil/courtpulse/network) · [Issues](https://github.com/rttss-sahil/courtpulse/issues) · [Pull Requests](https://github.com/rttss-sahil/courtpulse/pulls)

<!-- github-insights:end -->
