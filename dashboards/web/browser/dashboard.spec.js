import { test, expect } from "@playwright/test";
import { readFile } from "node:fs/promises";
test("Compare a site, change metric, export matching rows", async ({
  page,
}) => {
  await page.goto("/");
  await expect(page.locator(".card").first()).toContainText("171,339");
  await page.getByLabel("Site", { exact: true }).selectOption("Harbor");
  await page.getByText("7D", { exact: true }).click();
  await expect(page.locator(".card").first()).toContainText("15,021");
  await page.locator(".card").last().click();
  await expect(page.getByText("Energy value trend")).toBeVisible();
  const download = page.waitForEvent("download");
  await page.getByText("Export CSV").click();
  const csv = await readFile(await (await download).path(), "utf8");
  expect(csv.trim().split("\n")).toHaveLength(8);
  expect(csv).not.toContain("Summit");
});
test("Daily matrix supports keyboard inspection and filters", async ({
  page,
}) => {
  await page.goto("/matrix.html");
  const cells = page.locator("#heat rect");
  await expect(cells).toHaveCount(180);
  await cells.first().focus();
  await expect(page.locator("#selected")).toContainText("Jan 1");
  await page.locator("#field").selectOption("Grid export");
  await page.locator("#site").selectOption("Summit");
  await expect(page.locator("#bars .site")).toHaveCount(1);
  await expect(page.locator("#selected")).toContainText("Grid export");
  expect(
    await cells
      .last()
      .evaluate(
        (el) =>
          el.getBBox().x + el.getBBox().width <=
          el.ownerSVGElement.viewBox.baseVal.width,
      ),
  ).toBeTruthy();
});
test("Mobile layout contains its scroll regions", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 810 });
  for (const path of ["/", "/matrix.html", "/flows.html"]) {
    await page.goto(path);
    await expect(page.locator("h1")).toBeVisible();
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    ).toBeTruthy();
    if (path === "/")
      expect(
        (await page.locator(".card span svg").first().boundingBox()).width,
      ).toBeLessThan(24);
  }
});
test("Energy flows update both charts", async ({ page }) => {
  await page.goto("/flows.html");
  await expect(page.locator("#summary")).toContainText("171,339");
  await page.locator("#site").selectOption("Harbor");
  await page.locator("#days").selectOption("7");
  await expect(page.locator("#summary")).toContainText("15,021");
  await expect(page.locator("#bars svg")).toBeVisible();
  await expect(page.locator("#scatter circle")).toHaveCount(7);
});
test("Report renders the selected period on the server", async ({ page }) => {
  await page.goto("http://127.0.0.1:3008");
  await expect(page.locator("main")).toContainText("171,339 kWh");
  await page.getByText("7 days", { exact: true }).click();
  await expect(page.locator("main")).toContainText("over 7 days");
});
for (const [framework, port] of [
  ["Dash", 8050],
  ["Shiny", 8009],
]) {
  test(framework + " recomputes daily generation", async ({ page }) => {
    await page.goto("http://127.0.0.1:" + port);
    await expect(page.locator("#total")).toContainText("171,339", {
      timeout: 15000,
    });
    await page.locator("#days input").first().check();
    await expect(page.locator("#total")).toContainText("40,022");
  });
}
