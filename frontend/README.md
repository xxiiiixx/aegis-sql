# AegisSQL Workbench

Next.js App Router UI for the existing FastAPI query, SSE, and HITL approval APIs.

## Requirements

- Node.js 20.9 or newer
- AegisSQL FastAPI service running at `http://127.0.0.1:8000`
- The API service's normal PostgreSQL and LLM configuration
- A database ID that exists under the configured AegisSQL data directory

## Install and run

From this directory:

```bash
cp .env.example .env.local
npm install
npm run dev
```

Open [http://127.0.0.1:3000](http://127.0.0.1:3000).

The npm install step creates `package-lock.json`; commit that generated lockfile before treating the frontend dependency set as reproducible. The repository's collaboration rules require a developer to run dependency installation locally rather than having an agent install packages.

If FastAPI is not listening on the default address, set `AEGIS_API_BASE_URL` in `.env.local`. Next.js rewrites `/api/*` and `/health` to that server, including the SSE response, so the browser only talks to the same origin.

## Commands

```bash
npm run dev       # local development
npm run typecheck # TypeScript validation
npm test          # dependency-free Node.js unit tests
npm run build     # production build
npm start         # serve the production build
```

## Notes

- The workbench loads available SQLite database IDs from `GET /api/v1/databases` and lets you select one from the database dropdown. The API discovers databases by checking for matching `.sqlite` files under the configured data directory.
- Recent query references are stored in browser localStorage. Query state itself remains in the backend Checkpointer and is restored by thread ID.
- The UI never executes SQL directly. Read/write policy and approval validation remain enforced by FastAPI, LangGraph, Guard, and SQLite Authorizer.
- Browser EventSource automatically sends `Last-Event-ID` on reconnect. The UI closes the stream after a terminal query event.
