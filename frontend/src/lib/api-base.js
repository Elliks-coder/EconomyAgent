export const DEFAULT_API_BASE_URL = "http://127.0.0.1:8000/api/v1";

function getEnv(env) {
  if (env && typeof env === "object") {
    return env;
  }
  if (typeof process !== "undefined" && process.env) {
    return process.env;
  }
  return {};
}

export function getApiBaseUrl(env) {
  const resolvedEnv = getEnv(env);
  const configuredBase =
    typeof resolvedEnv.NEXT_PUBLIC_API_BASE_URL === "string"
      ? resolvedEnv.NEXT_PUBLIC_API_BASE_URL.trim()
      : "";
  if (!configuredBase) {
    return DEFAULT_API_BASE_URL;
  }
  return configuredBase.replace(/\/+$/, "");
}

export function buildApiUrl(path, env) {
  const rawPath = String(path || "").trim();
  if (!rawPath) {
    throw new Error("API path is required");
  }
  if (/^https?:\/\//i.test(rawPath)) {
    return rawPath;
  }

  const apiBaseUrl = getApiBaseUrl(env);
  if (rawPath.startsWith("/api/v1/")) {
    return `${apiBaseUrl}${rawPath.slice("/api/v1".length)}`;
  }
  if (rawPath.startsWith("/")) {
    return `${apiBaseUrl}${rawPath}`;
  }
  return `${apiBaseUrl}/${rawPath}`;
}
