import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";

// 엔진의 `health.build.fingerprint`와 같은 계산이다(src/local_assets_engine/fingerprint.py).
// 버전 문자열은 그대로라 코드가 바뀐 엔진을 가려내지 못한다. 두 구현은 같은 값을 내야 한다.
export const FINGERPRINT_SOURCES = ["src/local_assets_engine", "config/presets.json"];

function files(root, relative) {
  const target = path.join(root, relative);
  let stat;
  try { stat = fs.lstatSync(target); } catch { return []; }
  if (stat.isFile()) return [relative];
  if (!stat.isDirectory()) return [];
  const found = [];
  for (const entry of fs.readdirSync(target, { withFileTypes: true })) {
    // 실행이 남기는 바이트코드와 Finder 파일은 코드가 아니다.
    if (entry.name.startsWith(".") || entry.name === "__pycache__" || entry.name.endsWith(".pyc")) continue;
    const child = `${relative}/${entry.name}`;
    if (entry.isDirectory()) found.push(...files(root, child));
    else if (entry.isFile()) found.push(child);
  }
  return found;
}

export function codeFingerprint(root) {
  const digest = createHash("sha256");
  const names = FINGERPRINT_SOURCES.flatMap((source) => files(root, source))
    .sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  for (const relative of names) {
    const content = createHash("sha256").update(fs.readFileSync(path.join(root, relative))).digest("hex");
    digest.update(`${relative}\0${content}\n`);
  }
  return digest.digest("hex").slice(0, 16);
}
