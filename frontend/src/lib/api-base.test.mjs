import test from "node:test";
import assert from "node:assert/strict";

import { DEFAULT_API_BASE_URL, buildApiUrl, getApiBaseUrl } from "./api-base.js";

test("getApiBaseUrl falls back to the local backend when env is empty", () => {
  assert.equal(getApiBaseUrl({}), DEFAULT_API_BASE_URL);
});

test("getApiBaseUrl trims trailing slashes from NEXT_PUBLIC_API_BASE_URL", () => {
  assert.equal(
    getApiBaseUrl({ NEXT_PUBLIC_API_BASE_URL: "http://127.0.0.1:9000/api/v1/" }),
    "http://127.0.0.1:9000/api/v1",
  );
});

test("buildApiUrl maps legacy /api/v1 paths onto the backend base url", () => {
  assert.equal(
    buildApiUrl("/api/v1/research/task", {}),
    `${DEFAULT_API_BASE_URL}/research/task`,
  );
});

test("buildApiUrl keeps absolute urls unchanged", () => {
  const absoluteUrl = "https://example.com/api/v1/research/task";
  assert.equal(buildApiUrl(absoluteUrl, {}), absoluteUrl);
});
