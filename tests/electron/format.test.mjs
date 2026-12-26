import assert from "node:assert/strict";
import test from "node:test";

import {
  buildJobRequest, currentStage, escapeHtml, fileUrl, formatBytes, formatDuration,
} from "../../electron-app/shared/format.mjs";

test("2D request carries preset, trimmed subject and count", () => {
  assert.deepEqual(
    buildJobRequest({ kind: "2d", preset: "item-icon", subject: "  검 ", style: "", count: "4", seed: "" }),
    { recipe: "image", params: { preset: "item-icon", subject: "검", style: "", count: 4 } },
  );
});

test("3D from text goes straight to a mesh only with a single candidate", () => {
  const form = {
    kind: "3d", source: "text", preset: "prop-3d", subject: "상자", count: "1", seed: "7",
    pipelineType: "1024", textureSize: "2048", targetFaces: "0",
  };
  assert.deepEqual(buildJobRequest(form), {
    recipe: "text-to-3d",
    params: {
      preset: "prop-3d", subject: "상자", style: "", seed: 7, count: 1,
      pipelineType: "1024", textureSize: 2048, targetFaces: 0,
    },
  });
  assert.equal(buildJobRequest({ ...form, count: "4" }).recipe, "image");
});

test("3D from an image needs a path and uses the seed for the mesh", () => {
  assert.throws(() => buildJobRequest({ kind: "3d", source: "image" }), /이미지/);
  assert.deepEqual(
    buildJobRequest({
      kind: "3d", source: "image", imagePath: "/tmp/a.png", seed: "3",
      pipelineType: "512", textureSize: "1024", targetFaces: "30000",
    }),
    { recipe: "image-to-3d", params: { imagePath: "/tmp/a.png", pipelineType: "512", textureSize: 1024, targetFaces: 30000, meshSeed: 3 } },
  );
});

test("invalid input is rejected before it reaches the engine", () => {
  assert.throws(() => buildJobRequest({ kind: "2d", subject: " " }), /무엇을/);
  assert.throws(() => buildJobRequest({ kind: "2d", subject: "a", seed: "-1" }), /시드/);
});

test("2D model choice reaches the engine without affecting the 3D concept default", () => {
  const form = {kind: "2d", subject: "a traveler", preset: "anime-character", imageModel: "flux2-klein-4b-bf16", removeBackground: false};
  assert.equal(buildJobRequest(form).params.imageModel, "flux2-klein-4b-bf16");
  assert.equal(buildJobRequest(form).params.removeBackground, false);
  assert.equal(buildJobRequest({...form, kind: "3d", preset: "prop-3d"}).params.imageModel, undefined);
});

test("estimated time is approximate and never promises zero for an overrun", async () => {
  const { estimateLabel } = await import("../../electron-app/shared/format.mjs");
  assert.match(estimateLabel({remainingSeconds: 61, samples: 3}, "running"), /약 2분/);
  assert.match(estimateLabel({overdue: true, remainingSeconds: null}, "running"), /오래/);
  assert.match(estimateLabel({completionSeconds: null}, "queued"), /기록 부족/);
  assert.equal(estimateLabel({}, "cancelling"), "");
});

test("formatting helpers", () => {
  assert.equal(formatBytes(0), "–");
  assert.equal(formatBytes(1536), "1.5KB");
  assert.equal(formatBytes(20 * 2 ** 30), "20.0GB");
  assert.equal(formatDuration(4.26), "4.3초");
  assert.equal(formatDuration(75), "1분 15초");
  assert.equal(formatDuration(179.65), "3분 00초");
  assert.equal(formatDuration(3720), "1시간 02분");
  assert.equal(escapeHtml(`<a href="x">'&'</a>`), "&lt;a href=&quot;x&quot;&gt;&#39;&amp;&#39;&lt;/a&gt;");
  assert.equal(fileUrl("20260916-010203-abcd", "final/seed 1.png"), "/files/20260916-010203-abcd/final/seed%201.png");
  assert.equal(currentStage({ stages: [{ name: "a", state: "done" }, { name: "b", state: "running" }] }).name, "b");
});

test("quality request retains an explicitly disabled game variant", () => {
  const request = buildJobRequest({kind: "3d", source: "image", imagePath: "/tmp/a.png", gameFaces: "0"});
  assert.equal(request.params.targetFaces, 1000000);
  assert.equal(request.params.textureSize, 4096);
  assert.equal(request.params.gameFaces, 0);
});

test("engine self-test jobs are told apart from asset jobs", async () => {
  const { RECIPE_LABELS, isDiagnostic } = await import("../../electron-app/shared/format.mjs");
  assert.equal(isDiagnostic({ recipe: "selftest" }), true);
  assert.equal(isDiagnostic({ recipe: "image" }), false);
  assert.equal(isDiagnostic(null), false);
  // 보관 용량 화면은 작업 폴더를 그대로 보여 준다. 그때 쓸 이름이 있어야 한다.
  assert.ok(RECIPE_LABELS.selftest);
});

test("queue position, waiting vs processing time and finished jobs are told apart", async () => {
  const { jobsAhead, jobTimes, newlyFinished } = await import("../../electron-app/shared/format.mjs");
  const jobs = [
    { id: "c", state: "queued", createdAt: "2026-09-17T10:02:00+09:00" },
    { id: "b", state: "queued", createdAt: "2026-09-17T10:01:00+09:00" },
    { id: "a", state: "running", createdAt: "2026-09-17T10:00:00+09:00", startedAt: "2026-09-17T10:00:30+09:00" },
  ];
  assert.equal(jobsAhead(jobs, "c"), 2);
  assert.equal(jobsAhead(jobs, "b"), 1);
  assert.equal(jobsAhead(jobs, "a"), 0);
  const done = { createdAt: "2026-09-17T10:00:00+09:00", startedAt: "2026-09-17T10:01:00+09:00", finishedAt: "2026-09-17T10:04:30+09:00" };
  assert.deepEqual(jobTimes(done), { waited: 60, worked: 210 });
  assert.deepEqual(jobTimes({ createdAt: "2026-09-17T10:00:00+09:00" }, Date.parse("2026-09-17T10:00:40+09:00")), { waited: 40, worked: null });
  const before = new Map([["a", "running"], ["b", "queued"], ["x", "done"]]);
  const after = [{ id: "a", state: "done" }, { id: "b", state: "running" }, { id: "x", state: "done" }, { id: "n", state: "failed" }];
  assert.deepEqual(newlyFinished(before, after).map((job) => job.id), ["a"]);
  assert.deepEqual(newlyFinished(null, after), []);
});

test("findings read as sentences, keep their evidence and offer a clear button only while pending", async () => {
  const { findingText, findingsHtml, pendingFindings } = await import("../../electron-app/shared/format.mjs");
  const job = { id: "j1", findings: [
    { id: "f01", severity: "warn", code: "mesh.game_geometry_lost", where: "게임용 메시", assetId: "a01",
      params: { lostFraction: 0.35, lostMaxMeters: 0.296 }, evidence: ["game/compare.png"], review: "pending" },
    { id: "f02", severity: "fail", code: "image.final_empty", where: "후보 1", assetId: "a02", params: {}, evidence: [], review: "cleared" },
    { id: "f03", severity: "warn", code: "image.alpha_not_cutout", where: "3D 입력 이미지", assetId: null, params: {}, evidence: [], review: "pending" },
  ] };
  assert.equal(findingText(job.findings[0]), "품질본에서 보이던 면의 35.0%가 게임용에서 메워지거나 사라졌습니다(최대 296.0mm). 틈·홈·얇은 부분을 검수판에서 확인하세요.");
  assert.equal(findingText({ code: "unknown.code" }), "unknown.code");
  assert.deepEqual(pendingFindings(job).map((f) => f.id), ["f01", "f03"]);
  assert.deepEqual(pendingFindings(job, "a01").map((f) => f.id), ["f01", "f03"]);
  const html = findingsHtml(job, job.findings);
  assert.match(html, /href="\/files\/j1\/game\/compare\.png"/);
  assert.equal((html.match(/data-action="clear-finding"/g) || []).length, 2);
  assert.match(html, /<em>확인함<\/em>/);
});
