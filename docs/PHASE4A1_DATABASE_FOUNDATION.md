# Phase 4A-1 database foundation

Migration `0002_multi_user_foundation` adds the first multi-user database layer without
claiming existing data.

## What it adds

- A UUID-based `users` table with email, password-hash, active/admin flags, and timestamps.
- Nullable `owner_id` columns on `documents` and `chunks`.
- Owner-aware foreign keys and indexes.
- The `contextvault_owner` and `contextvault_app` PostgreSQL role principals as `NOLOGIN`
  placeholders. Runtime privileges and RLS policies are deliberately deferred to later
  Phase 4A work.
- The `pgcrypto` extension for UUID generation.

The original `0001_initial_postgres_schema.py` migration is unchanged. The global
`uq_chunks_chunk_key` constraint is also unchanged.

## Legacy data and rollback

Existing rows keep `owner_id = NULL`. Migration `0002` does not assign, delete, or
reassign ownership. A later explicit claiming workflow must complete before ownership
can become mandatory.

Downgrading removes the Phase 4A-1 schema objects but intentionally leaves the two role
principals in place because roles can be shared with other database administration and
must not be deleted implicitly.

This migration is a foundation only. Transaction-local identity, RLS policies, explicit
owner filters, app-role grants, and legacy claiming are not part of Phase 4A-1.

