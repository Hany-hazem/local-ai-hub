# The hub's Shell terminal: your own bash setup plus a `strata` command for Strata's terminal/ folder.
[ -f ~/.bashrc ] && . ~/.bashrc
strata() { "$HUB_STRATA_DIR/.venv/bin/python" "$HUB_STRATA_DIR/strata.py" "$@"; }
