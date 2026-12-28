# AtmoSyn deployment and environment variables

## Target

AtmoSyn deploys as one Cloudflare Worker named `atmosyn` (`wrangler.jsonc`) that serves:

- `/api/*` from `src/index.js` (`run_worker_first`), and
- static files from `public/` (SPA fallback to `index.html`).

No database, R2 bucket, Cron Trigger or paid Cloudflare add-on is required.

## GitHub Actions secrets (owner action required)

The workflow `.github/workflows/atmosyn.yml` deploys on pushes to `main` (and manually via `workflow_dispatch`). Add these two secrets in GitHub:

**Repository → Settings → Secrets and variables → Actions → New repository secret**

| Secret name | Value |
|---|---|
| `CLOUDFLARE_API_TOKEN` | Cloudflare API token with **Edit Cloudflare Workers** permissions (Workers Scripts: Edit; Workers Assets/KV as prompted; Account Settings: Read) |
| `CLOUDFLARE_ACCOUNT_ID` | Cloudflare account ID (Workers & Pages dashboard URL or account settings) |

Create the token in Cloudflare dashboard: **My Profile → API Tokens → Create Token → Edit Cloudflare Workers**. Never paste secrets in chat or commit them. The workflow fails with a clear error if either secret is missing.

Runtime environment variables: **none** are required. Open-Meteo APIs are free and keyless. No secret is read by the Worker at runtime.

## Workflow steps

1. **node-tests** (every push/PR): `npm ci`, `npm test`, start local Wrangler on port 8787, run 30 checks in `scripts/check_api.mjs`, stop Wrangler.
2. **python-tests** (every push/PR): Python 3.12, `pip install -r requirements.txt`, `PYTHONPATH=src pytest -q` (and the existing `.github/workflows/ci.yml` Python job remains).
3. **deploy** (push to `main` only, after both test jobs pass): secret check → `cloudflare/wrangler-action@v3` with `command: deploy` → verify with `curl /api/health`, home page contains "AtmoSyn", and 37 API checks in `scripts/check_api.mjs` (including live forecast inference checks) against `steps.deploy.outputs.deployment-url`.

Deployment failures are visible in the Actions run and block the verify step.

## First production deploy and live verification

After the secrets are saved, open the Actions tab, run **AtmoSyn CI and Deploy** on `main` (or push a commit to `main`). The workflow prints the deployment URL and runs the verification. Record the URL from the deploy step summary/logs. Production live verification is pending owner-side secrets; the app was verified locally with Wrangler and headless browser checks.

## Local commands

```bash
npm ci
npm test
npm run dev                                  # http://127.0.0.1:8787 (or --port)
ATMOSYN_URL=http://127.0.0.1:8787 node scripts/check_api.mjs
npm run deploy                               # after npx wrangler login, or with CLOUDFLARE_API_TOKEN/CLOUDFLARE_ACCOUNT_ID exported
```

The live forecast model binaries in `public/data/live_models/` are committed assets. To refresh snapshot data or live models after the Python pipeline or models change:

```bash
python scripts/export_atmosyn_data.py     # snapshot data, history, anomalies, metrics
python scripts/export_live_models.py      # live model binaries + validation fixture
python scripts/make_live_feature_fixture.py  # only if the feature formula changes
```

This requires the Python dependencies, `data/processed/` panel/app tables and saved `models/` artefacts. Live forecast requests call Open-Meteo at runtime (edge cache 5–10 minutes); no extra environment variables or paid services are needed. Free Workers plan has 10 ms CPU per request; a live forecast uses about 7.5 ms (AQI) / 2.4 ms (PM2.5) CPU once the model is loaded, so edge cache hits and isolate caching keep normal traffic within the free limit. Verify CPU on the first production request; a Workers Paid plan ($5/month) is optional if traffic or CPU needs grow.

## Existing Streamlit deployment (preserved)

The original Nimbora Streamlit app in `app/` and `deploy/` is untouched and stays live at `https://nimbora.streamlit.app` from `harshit2k9/Nimbora` branch `main` entry point `deploy/app/streamlit_app.py`. Rebuild the bundle with `python scripts/build_app_bundle.py`; full steps are in [deployment.md](deployment.md).

## Rollback

Cloudflare Worker deployments keep version history in the dashboard (**Workers & Pages → atmosyn → Deployments**); roll back to a previous version there. Or revert the commit on `main`; the workflow redeploys.
