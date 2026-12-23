-- The limit belongs to the authenticated user, across devices and audits.
-- Only the current day and a counter are retained. No questions or credentials.
create schema mc_private;
revoke all on schema mc_private from public, anon, authenticated;
grant usage on schema mc_private to authenticated;

create table mc_private.ai_usage (
    owner_id uuid primary key references auth.users(id) on delete cascade,
    usage_day date not null,
    used integer not null check (used between 1 and 10)
);
alter table mc_private.ai_usage enable row level security;
revoke all on mc_private.ai_usage from public, anon, authenticated;

-- No caller-supplied user, date or usage value. Row locking on the upsert
-- prevents concurrent requests from consuming the last question twice.
create function mc_private.ai_quota(consume boolean) returns integer
language plpgsql security definer set search_path = '' as $$
declare
    caller uuid := auth.uid();
    today date := (statement_timestamp() at time zone 'Asia/Kolkata')::date;
    total integer;
begin
    if caller is null or coalesce((auth.jwt()->>'is_anonymous')::boolean, false) then
        raise exception 'Sign in required' using errcode = '42501';
    end if;
    if consume is true then
        insert into mc_private.ai_usage as usage (owner_id, usage_day, used)
        values (caller, today, 1)
        on conflict (owner_id) do update
            set used = case when usage.usage_day < today then 1 else usage.used + 1 end,
                usage_day = today
            where usage.usage_day < today or (usage.usage_day = today and usage.used < 10)
        returning used into total;
        if not found then
            return -1;
        end if;
    else
        select used into total from mc_private.ai_usage where owner_id = caller and usage_day = today;
    end if;
    return 10 - coalesce(total, 0);
end;
$$;
revoke all on function mc_private.ai_quota(boolean) from public, anon, authenticated;
grant execute on function mc_private.ai_quota(boolean) to authenticated;

create function public.mc_ai_quota(consume boolean) returns integer
language sql security invoker set search_path = '' as $$
    select mc_private.ai_quota(consume);
$$;
revoke all on function public.mc_ai_quota(boolean) from public, anon, authenticated;
grant execute on function public.mc_ai_quota(boolean) to authenticated;
