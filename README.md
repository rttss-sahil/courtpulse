<p align="center">
  <img src="assets/banner.jpg" alt="CourtPulse — Badminton Vision AI & Interactive TV" width="100%" />
</p>

<h1 align="center">CourtPulse — Badminton Vision AI & Interactive TV</h1>

<p align="center"><strong>Multi-platform computer vision scoring, smash speed alerts, court homography, and broadcast-style scoreboard built with Flutter + PyTorch.</strong></p>

<!-- github-badges:start -->
[![Stars](https://img.shields.io/github/stars/rttss-sahil/courtpulse?style=flat-square&logo=github)](https://github.com/rttss-sahil/courtpulse/stargazers) [![Forks](https://img.shields.io/github/forks/rttss-sahil/courtpulse?style=flat-square&logo=github)](https://github.com/rttss-sahil/courtpulse/network/members) [![Issues](https://img.shields.io/github/issues/rttss-sahil/courtpulse?style=flat-square)](https://github.com/rttss-sahil/courtpulse/issues) [![PRs](https://img.shields.io/github/issues-pr/rttss-sahil/courtpulse?style=flat-square)](https://github.com/rttss-sahil/courtpulse/pulls) [![Contributors](https://img.shields.io/github/contributors/rttss-sahil/courtpulse?style=flat-square)](https://github.com/rttss-sahil/courtpulse/graphs/contributors) [![Last Commit](https://img.shields.io/github/last-commit/rttss-sahil/courtpulse?style=flat-square)](https://github.com/rttss-sahil/courtpulse/commits)

[![Top Language](https://img.shields.io/github/languages/top/rttss-sahil/courtpulse?style=flat-square)](https://github.com/rttss-sahil/courtpulse) [![Repo Size](https://img.shields.io/github/repo-size/rttss-sahil/courtpulse?style=flat-square)](https://github.com/rttss-sahil/courtpulse) [![License](https://img.shields.io/github/license/rttss-sahil/courtpulse?style=flat-square)](https://github.com/rttss-sahil/courtpulse) [![Release](https://img.shields.io/github/v/release/rttss-sahil/courtpulse?include_prereleases&style=flat-square)](https://github.com/rttss-sahil/courtpulse/releases) [![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg?style=flat-square)](https://github.com/rttss-sahil/courtpulse/pulls)

[![CI: Ci Release](https://github.com/rttss-sahil/courtpulse/actions/workflows/ci-release.yml/badge.svg)](https://github.com/rttss-sahil/courtpulse/actions/workflows/ci-release.yml)
<!-- github-badges:end -->

---

## Highlights

- **Custom Vision Models (`ml/train_courtpulse.py`)**
  - `CourtVisionNet`: 8x8 spatial detector for shuttlecock, player, face, racket, and court corners (`98.2%` validation class accuracy, `0.985` recall).
  - `FaceEmbedNet`: 32-D metric face encoder (`0.915` same-ID cosine vs `-0.049` diff-ID) for live player identification.
- **Automated `IN` / `OUT` Calling** — 4-corner perspective homography maps camera pixels to exact BWF court dimensions (`6.10m x 13.40m`), reporting line margins in centimeters with trajectory replay.
- **Smash Alerts & Tactical Cues** — Real-time shuttle velocity estimation (`km/h`) with smash detection (`> 135 km/h`) and positioning guidance.
- **Interactive TV Mode** — Second-screen broadcast scoreboard (`?tv=1`) with live bounding overlays, 2D BWF court radar, and clickable point checkout.

## Tech Stack

| Layer | Stack |
| --- | --- |
| App (Web, Android, iOS, macOS) | Flutter / Dart |
| Vision & ML | PyTorch (`CourtVisionNet`, `FaceEmbedNet`) |
| CI/CD | GitHub Actions (macOS ARM64 runner) |

## Repository Layout

| Path | Purpose |
| --- | --- |
| `app/` | Multi-platform Flutter scoreboard & TV client |
| `ml/` | PyTorch training & evaluation pipeline |
| `functions/` | Edge helper functions |

<!-- github-insights:start -->

---

## Star History

<a href="https://star-history.com/#rttss-sahil/courtpulse&Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=rttss-sahil/courtpulse&type=Date&theme=dark" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=rttss-sahil/courtpulse&type=Date" />
    <img alt="Star History" src="https://api.star-history.com/svg?repos=rttss-sahil/courtpulse&type=Date" />
  </picture>
</a>

## Contributors & Activity

<a href="https://github.com/rttss-sahil/courtpulse/graphs/contributors">
  <img alt="Contributors" src="https://contrib.rocks/image?repo=rttss-sahil/courtpulse" />
</a>

[Pulse](https://github.com/rttss-sahil/courtpulse/pulse) · [Commit Activity](https://github.com/rttss-sahil/courtpulse/graphs/commit-activity) · [Contributors](https://github.com/rttss-sahil/courtpulse/graphs/contributors) · [Network](https://github.com/rttss-sahil/courtpulse/network) · [Issues](https://github.com/rttss-sahil/courtpulse/issues) · [Pull Requests](https://github.com/rttss-sahil/courtpulse/pulls)

<!-- github-insights:end -->
