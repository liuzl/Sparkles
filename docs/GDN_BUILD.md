# Sparkles 3.16.0-gdn

The deployment branch keeps the upstream DFlash2 planner and adds a Qwen4 compatibility profile for SM121a. The engine selects legacy HC, GEMV, QSA and GDN launchers. The profile uses one warp and rounded division for the small router and restores the short-batch HC thresholds.

Use a full Git checkout of this fork, Python 3 and CUDA 13.5. The build reads four kernel translation units and their headers from commit 4c3031e90d49a428c7f513ab43e333e9befb5bc9. A shallow checkout or GitHub source archive without that object is insufficient. The generator renames the launchers and verifies the generated sources against pinned digests. It does not fetch code.

```sh
make -j4 server ENABLE_INKLING2=0 ENABLE_M5=0 ENABLE_GLIMMER=0
. ./tools/gdn-env.sh
./build/sparkles_server --help
```

Keep those flags in the server process environment. Supply model paths, PLE mode and serving settings separately. Use a fresh cache directory for each release. Clean the build after switching branches. Set SPARKLES_VERSION explicitly if packaging a different profile.
