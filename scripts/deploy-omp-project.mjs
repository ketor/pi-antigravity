import { build } from "bun";
import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { copyFile, mkdir, mkdtemp, readFile, rename, rm, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const kbRoot = path.resolve(process.env.KB_ROOT ?? path.join(homedir(), "Documents", "AI_David"));
const target = process.argv[2]
  ? path.resolve(process.argv[2])
  : path.join(kbRoot, ".omp", "extensions", "pi-antigravity");
const extensionsDir = path.dirname(target);
const agentDir = path.dirname(extensionsDir);

if (path.basename(target) !== "pi-antigravity" || path.basename(extensionsDir) !== "extensions") {
  throw new Error(`Deployment target must be an extensions/pi-antigravity directory: ${target}`);
}

const pkg = JSON.parse(await readFile(path.join(repo, "package.json"), "utf8"));
const entries = pkg.pi?.extensions;
if (!Array.isArray(entries) || entries.length === 0) {
  throw new Error("package.json has no pi.extensions entries");
}

const git = (...args) => execFileSync("git", args, { cwd: repo, encoding: "utf8" }).trim();
const commit = git("rev-parse", "HEAD");
const branch = git("branch", "--show-current");
const dirty = git("status", "--porcelain");
if (dirty) {
  throw new Error("Refusing to deploy uncommitted source changes; commit them first so the build is traceable");
}

await mkdir(extensionsDir, { recursive: true });
const staging = await mkdtemp(path.join(agentDir, ".pi-antigravity-stage-"));
let backup;
try {
  const result = await build({
    entrypoints: entries.map((entry) => path.join(repo, entry)),
    outdir: staging,
    target: "bun",
    format: "esm",
    splitting: true,
    external: [
      "@earendil-works/*",
      "@mariozechner/*",
      "@oh-my-pi/*",
      "typebox",
    ],
    naming: {
      entry: "[name].[ext]",
      chunk: "chunks/[name]-[hash].[ext]",
      asset: "assets/[name]-[hash].[ext]",
    },
  });
  if (!result.success) {
    throw new AggregateError(result.logs, "OMP project extension build failed");
  }

  const deployedEntries = entries.map((entry) => `./${path.basename(entry).replace(/\.ts$/, ".js")}`);
  for (const entry of deployedEntries) {
    if (!existsSync(path.join(staging, entry))) {
      throw new Error(`Missing bundled extension entry: ${entry}`);
    }
  }
  await writeFile(
    path.join(staging, "package.json"),
    `${JSON.stringify(
      {
        name: "pi-antigravity",
        version: pkg.version,
        private: true,
        type: "module",
        main: "./index.js",
        pi: { extensions: deployedEntries },
      },
      null,
      2,
    )}\n`,
  );
  await writeFile(
    path.join(staging, "omp-source.json"),
    `${JSON.stringify(
      {
        repository: "https://github.com/ketor/pi-antigravity",
        upstream: "https://github.com/Rahularya01/pi-antigravity",
        branch,
        commit,
      },
      null,
      2,
    )}\n`,
  );
  await copyFile(path.join(repo, "LICENSE"), path.join(staging, "LICENSE"));

  if (existsSync(target)) {
    backup = await mkdtemp(path.join(agentDir, ".pi-antigravity-backup-"));
    await rm(backup, { recursive: true });
    await rename(target, backup);
  }
  try {
    await rename(staging, target);
  } catch (error) {
    if (backup && !existsSync(target)) await rename(backup, target);
    throw error;
  }
  if (backup) await rm(backup, { recursive: true, force: true });
  console.log(`Deployed pi-antigravity ${commit} (${branch}) to ${target}`);
} finally {
  await rm(staging, { recursive: true, force: true });
}
