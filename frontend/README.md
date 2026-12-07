# ContextVault AI frontend

React + Vite + TypeScript + Tailwind dashboard for the existing ContextVault backend.

## Run locally

```powershell
cd D:\Rag_Ai\frontend
npm ci
Copy-Item .env.example .env
npm run dev
```

Open `http://127.0.0.1:5173`.

`VITE_USE_MOCK_API=true` (default) simulates upload progress and chat. Demo state is stored in
the browser. The mock does not send files or generate answers from their contents.

For live mode, set `VITE_USE_MOCK_API=false` and `VITE_API_BASE_URL=/api` in `frontend/.env`
and restart Vite. Start the backend from a separate terminal with the usual PostgreSQL, JWT,
object storage, and Ollama configuration. Use a development database at the current migration head.

```powershell
cd D:\Rag_Ai\backend
python -m uvicorn app.api.main:app --port 8000
```

Vite proxies `/api` to port 8000. Sign in with an existing ContextVault account.

- **Vault:** Select or drop multiple files, search documents, and filter uploads by status.
  Press **Pause** to stop an active transfer. After a pause, refresh or connection loss, use **Resume**
  and reselect the original file. The dashboard checks the file fingerprint and uses the server's
  saved byte offset. Partial jobs created before fingerprint support require a fresh upload.
  A failed processing job can be retried by submitting the file as a new upload.
- **Chat:** Start a conversation or use the history sidebar. Live answers show Ollama tokens as
  they arrive and replace the draft with the saved answer and citations at completion. Follow-up
  questions are retrieved independently against the vault.
- **Settings:** Check your account, role and connection mode, or sign out. Live sign-in lasts for
  the browser tab and is subject to the server's JWT expiry.

After the server confirms **Uploaded**, you can close the page while the backend processes the job.
Keep the backend running during processing.

Use HTTPS or localhost for file verification in the browser. With Node 24, run
`npm test` for upload checkpoints and chat behavior, and `npm run build`
for the TypeScript and production bundler check.

## Dashboard and citations

Login opens `#dashboard`. The sidebar links to documents and uploads, chat, conversation history
and settings. The notification bell lists recent completed and failed jobs from the signed-in
user's upload feed. In chat, select a bracketed reference or its title to view the cited PDF
page or seek to the cited time in a media file. Legacy references retain their saved locator.
The preview endpoint requires both the document and its linked upload to belong to the caller.

Run `npm run lint`, `npm test` and `npm run build` from this directory. The PostgreSQL CI job also
opens the live production build in Chromium, signs in and verifies PDF, video and legacy previews.
