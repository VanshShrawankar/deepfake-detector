import { readFileSync } from "node:fs";
// The detector's states in a real browser, without running the real model.
// Usage: npm run build && npm run test:ui   (needs Google Chrome)
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { after, before, test } from "node:test";
import { chromium } from "playwright-core";

const PORT = 3199;
const LAUNCHED = readFileSync(new globalThis.URL("../lib/site.ts", import.meta.url), "utf8").includes("launched: true");
const URL = `http://localhost:${PORT}`;
let server, browser;

before(async () => {
  server = spawn("node", ["scripts/serve.mjs"], { env: { ...process.env, PORT }, stdio: ["ignore", "pipe", "inherit"] });
  await new Promise((ready) => server.stdout.once("data", ready));
  browser = await chromium.launch({ channel: "chrome", args: ["--use-fake-device-for-media-stream"] });
});
after(async () => {
  await browser?.close();
  server?.kill();
});

/** Opens the home page and reports every request for the model. */
async function open({ width = 1280, prepare, permissions = [] } = {}) {
  const context = await browser.newContext({ viewport: { width, height: 900 }, reducedMotion: "reduce", permissions });
  const model = [];
  const others = [];
  await context.route("**/*", (route) => {
    const request = route.request();
    if (/\/model\//.test(request.url())) model.push(request.url());
    if (request.method() !== "GET" || !request.url().startsWith(URL)) others.push(request.url());
    return route.fallback();
  });
  const page = await context.newPage();
  await prepare?.(page, context);
  await page.goto(URL);
  return { page, context, model, others };
}

/** A one-channel WAV file with a quiet tone. */
function wav(seconds, loud = 0.3) {
  const rate = 16000;
  const n = Math.round(seconds * rate);
  const file = Buffer.alloc(44 + n * 2);
  file.write("RIFF", 0); file.writeUInt32LE(36 + n * 2, 4); file.write("WAVEfmt ", 8);
  file.writeUInt32LE(16, 16); file.writeUInt16LE(1, 20); file.writeUInt16LE(1, 22);
  file.writeUInt32LE(rate, 24); file.writeUInt32LE(rate * 2, 28); file.writeUInt16LE(2, 32); file.writeUInt16LE(16, 34);
  file.write("data", 36); file.writeUInt32LE(n * 2, 40);
  for (let i = 0; i < n; i++) file.writeInt16LE(Math.round(Math.sin(i / 10) * loud * 32767), 44 + i * 2);
  return { name: "clip.wav", mimeType: "audio/wav", buffer: file };
}
const alert = (page) => page.getByRole("alert").filter({ hasText: /\w/ });
const choose = (page, file) => page.setInputFiles('input[type="file"]', file);

test("the model is only downloaded when someone starts a check, and a failed download can be retried", async () => {
  const { page, context, model, others } = await open({
    prepare: (_, context) => context.route("**/model/**", (route) => route.abort()),
  });
  await choose(page, wav(3));
  await page.getByRole("button", { name: "Check this voice" }).waitFor();
  assert.equal(model.length, 0);
  await page.getByRole("button", { name: "Check this voice" }).click();
  assert.match(await alert(page).innerText(), /didn't finish downloading/);
  assert.equal(await page.getByText("clip.wav").count(), 1, "the clip is still there");
  let again = 0;
  await context.route("**/model/**", (route) => { again += 1; return route.abort(); });
  await page.getByRole("button", { name: "Try again" }).click();
  await page.waitForFunction(() => /didn't finish/.test(document.querySelector("main [role=alert]")?.textContent ?? ""));
  assert.ok(again > 0, "a retry asks for the model again");
  assert.deepEqual(others, [], "nothing is uploaded or sent elsewhere");
  await context.close();
});

test("files that can't be checked get a clear message", async () => {
  const { page, context } = await open();
  for (const [file, message] of [
    [{ name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("hello") }, /isn't supported/],
    [{ name: "broken.mp3", mimeType: "audio/mpeg", buffer: Buffer.from("not audio") }, /can't read that file/],
    [wav(65), /Trim it to 60 seconds/],
    [wav(0.2), /too short/],
    [wav(3, 0), /silent/],
  ]) {
    await choose(page, file);
    await alert(page).filter({ hasText: message }).waitFor({ timeout: 5000 });
  }
  await context.close();
});

test("a blocked microphone is explained", async () => {
  const { page, context } = await open({
    prepare: (page) => page.addInitScript(() => {
      navigator.mediaDevices.getUserMedia = () => Promise.reject(new DOMException("no", "NotAllowedError"));
    }),
  });
  await page.getByRole("button", { name: "Record my voice" }).click();
  await alert(page).filter({ hasText: /Microphone access is blocked/ }).waitFor({ timeout: 5000 });
  await context.close();
});

test("a browser that can't record can still upload", async () => {
  const { page, context } = await open({ prepare: (page) => page.addInitScript(() => delete window.MediaRecorder) });
  await page.getByText("This browser can't record here").waitFor({ timeout: 5000 });
  assert.ok(await page.getByRole("button", { name: "Record my voice" }).isDisabled());
  assert.ok(await page.getByRole("button", { name: "Choose a file" }).isEnabled());
  await context.close();
});

test("an old browser gets an explanation instead of a broken detector", async () => {
  const { page, context } = await open({ prepare: (page) => page.addInitScript(() => delete window.WebAssembly) });
  await page.getByText("This browser is too old for the detector").waitFor({ timeout: 5000 });
  assert.equal(await page.getByRole("button", { name: "Choose a file" }).count(), 0);
  await context.close();
});

test("nothing is wider than the screen, and search engines are kept out until launch", async () => {
  for (const width of [375, 768, 1440]) {
    const { page, context } = await open({ width });
    for (const path of ["/", "/research"]) {
      await page.goto(URL + path);
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0, `${path} at ${width}`);
      const robots = page.locator('meta[name="robots"]');
      if (LAUNCHED) assert.equal(await robots.count(), 0);
      else assert.match(await robots.getAttribute("content"), /noindex/);
      assert.match(await page.locator('meta[property="og:image"]').first().getAttribute("content"), /^https:.*opengraph-image/);
    }
    await context.close();
  }
});

test("the weak-spots and version 3.1 sections show v2, v3 and v3.1, and v2 stays the live model", async () => {
  const { page, context } = await open({ width: 375 });
  for (const id of ["weak-spots", "v3-1"]) assert.ok(await page.locator(`#${id}`).count(), `#${id} is missing`);
  const rule = page.getByRole("region", { name: "The release rule for version 3.1" });
  assert.equal(await rule.locator("tbody tr").count(), 8);
  assert.equal(await rule.getByText("failed").count(), 2);
  assert.ok(await page.locator("#weak-spots").getByText("v3.1").first().isVisible());
  const chip = page.locator("#weak-spots label.chip", { hasText: "Fakes missed" }).first();
  await chip.click();
  assert.ok(await chip.locator("input").isChecked());
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
  await context.close();
});
