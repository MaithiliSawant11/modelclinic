"""Hosted entry point. Only public client configuration belongs here."""
from app import run_app

# Public client identifier only. Access requires each user's own Supabase session.
# Forks should point at their own project after applying the SQL migration.
run_app((
    "https://lgalutdtfelbsldteesd.supabase.co",
    "sb_publishable_fDABfR2M-rWkUzGYVmBLbw_WUmZTp3R",
))
