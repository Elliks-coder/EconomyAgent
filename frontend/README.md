# Frontend

Next.js frontend for the EconomyAgent research workflow.

## Responsibilities

- Submit research tasks to the backend
- Stream progress and final report events over SSE
- Render report markdown and generated attachments

## Local Development

```bash
cd frontend
npm install
npm run dev
```

Default URL: `http://127.0.0.1:3001`

The frontend expects the backend API at:

`http://127.0.0.1:8000/api/v1`

If you want to point to a different backend, set:

```bash
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000/api/v1
```

See the repository root [README](../README.md) for full project setup.
