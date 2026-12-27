// Run against an already started local Studio. Playwright is a test-only dependency.
const assert = require("node:assert/strict");
const { chromium, firefox, webkit } = require("playwright");

// Exercise slow and out-of-order responses against a single simulation.
// Changing only snapshot time keeps every request on the same model.
async function checkUpdates(page, root) {
  const requests = [];
  const matches = (path, time) => url => url.origin === root.origin &&
    url.pathname === "/api/" + path && (time === undefined || url.searchParams.get("time") === time);
  page.on("request", request => {
    const url = new URL(request.url());
    if (matches("render")(url) || matches("measure")(url)) requests.push(url);
  });
  async function hold(path, time) {
    let release;
    const gate = new Promise(resolve => { release = resolve; });
    const match = matches(path, time);
    await page.route(match, async route => { await gate; await route.continue(); }, {times: 1});
    return {release, started: page.waitForRequest(r => match(new URL(r.url())))};
  }
  function checkPairs(...times) {
    assert.equal(requests.length, 2 * times.length, "Unexpected number of preview requests");
    times.forEach((time, i) => {
      const pair = requests.slice(i * 2, i * 2 + 2);
      assert.deepEqual(pair.map(url => url.pathname).sort(), ["/api/measure", "/api/render"]);
      const query = new URLSearchParams(requests[0].search);
      query.set("time", time);
      for (const url of pair) assert.equal(url.searchParams.toString(), query.toString());
    });
  }
  const time = page.locator("#time"), play = page.locator("#play");
  const setTime = value => time.evaluate((input, next) => {
    input.value = next;
    input.dispatchEvent(new Event("input", {bubbles: true}));
  }, value);
  // Let both the 200 ms input debounce and a full 1500 ms playback tick elapse.
  const waitTick = () => page.evaluate(() => new Promise(resolve => setTimeout(resolve, 1700)));
  async function expectEmpty() {
    assert.equal(await page.locator("#frame").getAttribute("src"), null);
    assert.equal(await page.locator("#metrics .card").count(), 0);
  }
  async function visible(value) {
    await page.waitForFunction(expected => {
      const img = document.querySelector("#frame");
      return img.complete && img.naturalWidth === 960 && img.naturalHeight === 540 &&
        new URL(img.src).searchParams.get("time") === expected && document.querySelector("#metrics .card");
    }, value);
  }

  const initial = await hold("measure");
  // Only the first render needs a cold simulation. All later waits use the
  // normal Playwright deadline and the same cached model.
  const firstImage = page.waitForResponse(r => matches("render")(new URL(r.url())), {timeout: 240000});
  await page.goto(root.href, {waitUntil: "domcontentloaded"});
  await initial.started;
  const start = await time.inputValue();
  await play.click();
  for (const value of ["0.25", "1", "1.5"]) await setTime(value);
  await waitTick();
  assert.equal(await time.inputValue(), "1.5");
  assert.equal(await (await firstImage).finished(), null);
  checkPairs(start);
  await expectEmpty();

  // Let the old measurements arrive. Hold the new image until the new
  // measurements finish, so neither half of either pair can appear alone.
  const latest = await hold("render", "1.5");
  const measured = page.waitForResponse(r => matches("measure", "1.5")(new URL(r.url())));
  initial.release();
  await latest.started;
  const report = await (await measured).json();
  await expectEmpty();
  checkPairs(start, "1.5");

  const step = await hold("measure", "2");
  latest.release();
  await visible("1.5");
  const values = await page.locator("#metrics .v").allTextContents();
  assert.deepEqual(values.slice(0, 2), [report.vp_km_s.toFixed(2) + " km/s", report.vs_km_s.toFixed(2) + " km/s"]);
  await step.started;
  await waitTick();
  await visible("1.5");
  assert.equal(await time.inputValue(), "2");
  checkPairs(start, "1.5", "2");
  await play.click();
  step.release();
  await visible("2");
  assert.equal(await play.getAttribute("aria-pressed"), "false");

  await page.route(matches("measure", "2.5"), route => route.fulfill({status: 503, body: "Unavailable"}), {times: 1});
  await setTime("2.5");
  await page.locator("#retry").waitFor({state: "visible"});
  assert.match(await page.locator("#status").textContent(), /failed/i);
  await expectEmpty();
  checkPairs(start, "1.5", "2", "2.5");
  await page.locator("#retry").click();
  await visible("2.5");
  assert.equal(await page.locator("#status").textContent(), "Ready");
  assert.ok(await page.locator("#retry").isHidden());
}

async function main() {
  const root = new URL(process.argv[2]);
  assert.equal(root.protocol, "http:");
  assert.equal(root.hostname, "127.0.0.1");
  const engine = process.env.STUDIO_BROWSER || "chromium";
  const type = {chromium, firefox, webkit}[engine];
  assert.ok([chromium, firefox, webkit].includes(type), "Unsupported STUDIO_BROWSER");
  const browser = await type.launch(type === chromium ? {executablePath: process.env.CHROMIUM_PATH} : {});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.route("**/*", route =>
      new URL(route.request().url()).origin === root.origin ? route.continue() : route.abort());
    await checkUpdates(page, root);
    await page.waitForLoadState("networkidle", {timeout:12000});
    for (const width of [1280, 900, 800, 768, 420, 390, 360, 320]) {
      await page.setViewportSize({width, height: 800});
      await page.evaluate(() => new Promise(resolve =>
        requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const layout = await page.evaluate(() => {
        const controls = Array.from(document.querySelectorAll("button,select,input,textarea"))
          .filter(item => item.offsetWidth && item.offsetHeight);
        return {
          page: document.documentElement.scrollWidth,
          count: controls.length,
          outside: controls.filter(item => {
            const box = item.getBoundingClientRect();
            return box.left < -1 || box.right > window.innerWidth + 1;
          }).map(item => item.id || item.textContent.trim().slice(0, 40))
        };
      });
      assert.ok(layout.count > 0, "No controls rendered");
      assert.equal(layout.page, width, "Unexpected horizontal page scroll at " + width);
      assert.deepEqual(layout.outside, [], "Offscreen controls at " + width);
    }
    const unlabelled = await page.locator("input,select,textarea").evaluateAll(fields =>
      fields.filter(field => field.type !== "hidden" && !field.labels?.length &&
        !field.getAttribute("aria-label") && !field.getAttribute("aria-labelledby"))
        .map(field => field.id || field.tagName));
    assert.deepEqual(unlabelled, [], "Missing label");
    assert.deepEqual(errors, []);
    const schemes = await page.locator("select").evaluateAll(fields =>
      fields.map(field => getComputedStyle(field).colorScheme));
    assert.ok(schemes.length > 0, "Expected a native menu");
    assert.ok(schemes.every(s => s.split(" ").includes("dark")),
      "Use a dark native menu background with the light Studio text");
    console.log(engine + " Studio passed at eight widths with paired previews, playback and retry");
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
