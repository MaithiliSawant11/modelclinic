-- This schema is for the hosted version only. Never import shared local histories.
create table public.mc_audits (
    id bigint generated always as identity primary key,
    owner_id uuid not null default auth.uid() references auth.users(id) on delete cascade,
    created timestamptz not null default now(),
    notebook text not null check (length(notebook) <= 512),
    dataset text not null check (length(dataset) <= 512),
    model_version text not null,
    report jsonb not null,
    chunks jsonb not null,
    unique (owner_id, id)
);
create table public.mc_messages (
    id bigint generated always as identity primary key,
    owner_id uuid not null default auth.uid() references auth.users(id) on delete cascade,
    run bigint not null,
    question text not null check (length(question) between 1 and 600),
    reply jsonb not null,
    foreign key (owner_id, run) references public.mc_audits(owner_id, id) on delete cascade
);
create index mc_messages_owner_run on public.mc_messages(owner_id, run, id);

alter table public.mc_audits enable row level security;
alter table public.mc_messages enable row level security;
revoke all on public.mc_audits, public.mc_messages from public, anon, authenticated;
grant select, delete on public.mc_audits, public.mc_messages to authenticated;
grant insert (notebook, dataset, model_version, report, chunks) on public.mc_audits to authenticated;
grant insert (run, question, reply) on public.mc_messages to authenticated;
create policy own_audits on public.mc_audits for all to authenticated
    using (owner_id = (select auth.uid())) with check (owner_id = (select auth.uid()));
create policy own_messages on public.mc_messages for all to authenticated
    using (owner_id = (select auth.uid())) with check (owner_id = (select auth.uid()));
