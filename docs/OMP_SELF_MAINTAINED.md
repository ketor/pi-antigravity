# Self-maintained OMP project extension

This fork keeps upstream `Rahularya01/pi-antigravity` as a read-only reference and maintains OMP changes on the `omp` branch. The normal installation is a project extension under AI_David, not an OMP plugin managed from npm.

## Layout

| Role                       | Location                                                          |
| -------------------------- | ----------------------------------------------------------------- |
| Source, tests, Git history | `~/Documents/git/pi-antigravity`                                  |
| Public fork                | `https://github.com/ketor/pi-antigravity` (`omp` branch)          |
| Upstream reference         | `https://github.com/Rahularya01/pi-antigravity` (`upstream/main`) |
| Generated OMP deployment   | `~/Documents/AI_David/.omp/extensions/pi-antigravity`             |

The deployment contains bundled JavaScript, a small package manifest, license, and `omp-source.json` recording the exact source commit. It deliberately has no `.git`, `node_modules`, source tree, or test directory. Shared chunks preserve the original module graph across the four extension entry points. OMP/Pi host packages remain external and resolve through OMP's legacy-Pi compatibility layer; other runtime dependencies are bundled.

Synology Drive synchronizes the generated deployment to other machines. Those machines do not need Bun or package installation to load it, but each still needs a compatible OMP, the official `agy` CLI on `PATH`, and its own Antigravity authentication. Credentials and the `agy` binary are not synchronized by this setup.

## Deploy a committed revision

```bash
cd ~/Documents/git/pi-antigravity
git switch omp
bun scripts/deploy-omp-project.mjs
```

The script refuses uncommitted source so every deployed bundle is traceable to a Git commit. It builds in a staging directory and atomically swaps the generated project extension into place. Set `KB_ROOT` or pass an explicit `extensions/pi-antigravity` target to deploy elsewhere.

Restart OMP after changing the deployment. Do not reinstall or upgrade `pi-antigravity` through `omp plugin`; that would register a second provider alongside the project extension.

## Follow upstream

```bash
cd ~/Documents/git/pi-antigravity
bash scripts/rebase-omp.sh
git push --force-with-lease origin omp
```

The update script:

1. Requires a clean worktree.
2. Fetches `upstream/main` and rebases `omp` onto it.
3. Installs lockfile-pinned dependencies and runs typecheck, lint, and tests.
4. Rebuilds and deploys the KB project extension.

It does not push automatically. If rebase stops on conflicts, resolve them, run `git rebase --continue`, and rerun the script. Because rebasing rewrites local commit IDs, publish only with `--force-with-lease`.
