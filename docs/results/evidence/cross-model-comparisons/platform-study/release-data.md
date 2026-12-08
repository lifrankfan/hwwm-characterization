# Characterization data release

The data are distributed as a compressed GitHub Release asset, separately from
Git history. This avoids requiring Delta access or cloning hundreds of megabytes
of raw files. **Publication is pending**: the local archive is prepared, but this
session has no authenticated GitHub client. Do not treat the intended URL below
as an already published release.

Intended destination:
[characterization-2026-11-13](https://github.com/lifrankfan/hwwm-characterization/releases/tag/characterization-2026-11-13).

## Prepare and publish

From the repository root:

```bash
python benchmarks/package_results.py
```

This creates `.local/releases/characterization-2026-11-13.tar.gz` and
`.local/releases/SHA256SUMS`. It reads back the entire archive and verifies every
included file against its SHA-256 hash. The embedded
`CHARACTERIZATION-MANIFEST.json` inventories paths, sizes, hashes, packaging commit,
and dirty-worktree status. Per-run source snapshots remain the authority for the
code that executed; the packaging commit alone does not identify measurement code.

Included: complete retained result directories, original measurement JSON,
samples, traces, source snapshots, manifests, plots, CSV, counter reports,
calibration, accounting, and validity audits. Earlier failed collections remain
included. Excluded: Codex watcher state, Python bytecode, locks, local text logs,
Slurm stdout, inputs/weights, environments, and caches. Raw capture metadata is not
rewritten; it includes original filesystem paths and device identifiers. The
original Delta logs remain available separately as described in the
[handoff](run-data.md).

After reviewing and committing the repository changes, push that commit, rebuild
the archive so it records the final packaging commit, and publish from an
authenticated GitHub CLI:

```bash
git push origin HEAD
python benchmarks/package_results.py
gh release create characterization-2026-11-13 \
  --repo lifrankfan/hwwm-characterization \
  --target "$(git rev-parse HEAD)" \
  --title "A40 and H200 world-model characterization data" \
  --notes-file docs/characterization-release-notes.md \
  .local/releases/characterization-2026-11-13.tar.gz \
  .local/releases/SHA256SUMS
```

Confirm the release assets are downloadable, then update this page's pending
status. The script does not upload anything or create a Git commit itself.

## Download and restore

Once published, download both assets from the release page into a fresh repository
checkout. Then run:

```bash
sha256sum -c SHA256SUMS
tar -xzf characterization-2026-11-13.tar.gz
```

This restores `results/` under the checkout root so relative documentation links
work. Extract into a fresh checkout to avoid replacing locally modified results.
The archive does not contain pretrained weights or datasets; obtain those through
[SETUP.md](../../shared-methodology/environment/SETUP.md) only if running inference or the full artifact audit.

Analysis of existing samples and traces does not need a GPU. Use the DINO
environment for plotting. Full capture metadata auditing also requires the pinned
submodules, DINO patch, cached pinned DINOv2 source, and downloaded artifacts. The
recorded audit remains useful without those inputs but is not a new verification
of files on the recipient's machine.

The archive preserves the known one-iteration convergence failure: **25/26
collection requirements pass**. See the [results](gpu-study-results.md#14-remaining-evidence).
