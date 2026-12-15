# Changelog

## 0.1.0 (2026-12-15)
First public release.
* Warm runner pool (`FASTSIM=1` + `hook/`), in-process resets, `mem:` checkpoints, `batch` command, Windows timer fix.
* Verified: 200/200 saved fights self-consistent (188/200 identical to the stock runner; the rest is a timing race in the stock
  runner), A-vs-A 405/405 identical, whole games statistically equal and ~15x faster wall under load. See docs/VERIFICATION.md.
* Tools: verify, rollout search, elite bench, fight specs, fight-gym throughput, cross-platform gate; play archive; GPU inference server.
* Known limits: Linux untested; archive resume not exact (`load_save` loses Unknown-room odds and map RNG); mid-combat state cannot be cloned.
