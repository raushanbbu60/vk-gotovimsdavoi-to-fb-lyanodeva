function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function fetchVkJson(endpoint, params) {
  const qs = new URLSearchParams({ ...params, v: "5.199" });
  const url = `https://api.vk.com/method/${endpoint}?${qs.toString()}`;
  let lastErr;
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const resp = await fetch(url, { method: "GET" });
      if (!resp.ok) throw new Error(`VK HTTP ${resp.status}`);
      const data = await resp.json();
      if (data.error) throw new Error(`VK API ${data.error.error_code}: ${data.error.error_msg}`);
      return data.response || {};
    } catch (err) {
      lastErr = err;
      if (attempt < 2) await sleep(700 * (attempt + 1));
    }
  }
  throw lastErr;
}

async function fetchLatestVkKey(env) {
  const ownerId = env.VK_OWNER_ID || "-233024609";
  const [wall, vids] = await Promise.all([
    fetchVkJson("wall.get", { owner_id: ownerId, count: "8", access_token: env.VK_TOKEN }),
    fetchVkJson("video.get", { owner_id: ownerId, count: "8", access_token: env.VK_TOKEN }).catch(() => ({ items: [] })),
  ]);

  const candidates = [];
  for (const p of wall.items || []) {
    if (p.marked_as_ads === 1 || p.is_pinned === 1) continue;
    const hasMedia = (p.attachments || []).some((a) => a.type === "video" || a.type === "photo");
    if (hasMedia && p.id) {
      candidates.push({ key: `wall_${p.id}`, ts: Number(p.date || 0) });
    }
  }
  for (const v of vids.items || []) {
    if (v.id && v.owner_id) {
      candidates.push({ key: `vid_${v.owner_id}_${v.id}`, ts: Number(v.date || 0) });
    }
  }
  if (candidates.length === 0) return null;
  candidates.sort((a, b) => a.ts - b.ts);
  return candidates[candidates.length - 1].key;
}

async function triggerGithubWorkflow(env) {
  const url = `https://api.github.com/repos/${env.GITHUB_OWNER}/${env.GITHUB_REPO}/actions/workflows/${env.GITHUB_WORKFLOW}/dispatches`;
  let lastErr;
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const resp = await fetch(url, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.GITHUB_PAT}`,
          Accept: "application/vnd.github+json",
          "User-Agent": "vk-gotovimsdavoi-watcher",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ ref: env.GITHUB_REF || "main" }),
      });
      if (resp.ok) return;
      throw new Error(`GitHub dispatch failed (${resp.status}): ${(await resp.text()).slice(0, 200)}`);
    } catch (err) {
      lastErr = err;
      if (attempt < 2) await sleep(1000 * (attempt + 1));
    }
  }
  throw lastErr;
}

export default {
  async fetch() {
    return new Response("VK @gotovimsdavoi 1-minute watcher is active.\n", {
      status: 200,
      headers: { "content-type": "text/plain; charset=utf-8" },
    });
  },

  async scheduled(event, env, ctx) {
    const latestKey = await fetchLatestVkKey(env);
    if (!latestKey) {
      console.log("No VK posts/videos found.");
      return;
    }
    const kvKey = "latest:gotovimsdavoi";
    const seenKey = "seen:gotovimsdavoi";
    const prevKey = await env.VK_GOTOVIMSDAVOI_STATE.get(kvKey);
    let seen = [];
    try {
      const rawSeen = await env.VK_GOTOVIMSDAVOI_STATE.get(seenKey);
      if (rawSeen) seen = JSON.parse(rawSeen);
    } catch (_) {}
    if (!Array.isArray(seen)) seen = [];
    if (prevKey && !seen.includes(prevKey)) seen.push(prevKey);

    if (!seen.includes(latestKey)) {
      await triggerGithubWorkflow(env);
      seen.push(latestKey);
      await env.VK_GOTOVIMSDAVOI_STATE.put(kvKey, latestKey);
      await env.VK_GOTOVIMSDAVOI_STATE.put(seenKey, JSON.stringify(seen.slice(-30)));
      console.log(`New VK item detected: ${latestKey} (was: ${prevKey || "none"}). Triggered GitHub Actions.`);
    } else {
      console.log(`Checked @gotovimsdavoi; no new items (${latestKey}).`);
    }
  },
};
