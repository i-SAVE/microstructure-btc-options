#!/usr/bin/env bash
# Run only in a clean destination. Reference data are never overwritten.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=2 PYTHONDONTWRITEBYTECODE=1
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="${SIM_PYTHON:-python3.12}"
MPY="${MARKET_PYTHON:-python3.13}"
MODE="${1:-verify}"
if [[ $MODE == verify ]]; then
    cd "$ROOT"
    if [[ -f SHA256SUMS ]]; then sha256sum --quiet -c SHA256SUMS; fi
    "$PY" verify.py
    exit 0
fi
if [[ $MODE == quick && ! -d "$ROOT/bounds" ]]; then "$PY" "$ROOT/verify.py"; exit 0; fi
if [[ $MODE == audit || $MODE == cost || $MODE == recalibrate ]]; then
    if [[ ! -d "$ROOT/bounds" ]]; then echo "This mode needs the hourly archive. Use market to rebuild from the input manifest."; exit 2; fi
fi

if [[ $# -ge 2 ]]; then
    DEST="$2"; mkdir "$DEST"
else
    DEST="$(mktemp -d "${TMPDIR:-/tmp}/pe6.XXXXXXXX")"
fi
echo "Output directory $DEST"
cp -R "$ROOT"/{code,original,reference,inputs.csv} "$DEST/"
"$PY" "$ROOT/code/snapshot.py" "$DEST"
cd "$DEST"
mkdir -p work results figures
stage_test_data() {
    for name in hourly bounds regular variants; do cp -R "$ROOT/$name" .; done
}
copy_simulations() {
    for f in frozen.json calibration_train.csv continuous.csv discrete.csv stress.csv large.csv positive.csv hd_cal.csv hd_check.csv hd_frozen.json; do
        cp "$ROOT/results/$f" results/
    done
}
fetch_data() {
    if [[ -d "$ROOT/raw" ]]; then ln -s "$ROOT/raw" raw; "$PY" code/inputs.py
    else "$PY" code/inputs.py --fetch; fi
    "$MPY" code/panels.py
}
initial_test() {
    for s in estimation estimation_mid backtest extra hedge_quote_iv table_values; do "$MPY" "base/code/$s.py" base >"work/$s.log"; done
    "$MPY" code/timeblock_tables123.py base >work/timeblock.log
    "$MPY" code/quote_ci.py
    "$MPY" code/verify_base.py
}
variants_test() {
    "$MPY" code/variants.py BTC order 0
    "$MPY" code/variants.py BTC order 1 0812 1007 0701
    "$MPY" code/features.py
    mkdir -p variants/order_rvgap
    "$MPY" code/forecast_audit.py
    for a in BTC ETH; do "$MPY" code/variants.py "$a" order_rvgap 1; done
}
recalibrate() {
    "$PY" code/bounds.py
    "$PY" code/market.py
}
replay_market() {
    "$PY" code/report.py
    "$PY" code/revised.py
    "$PY" code/compare.py order_rvgap BTC
    "$PY" code/compare.py order_rvgap ETH
    "$PY" code/bridge.py
    "$PY" code/historical_factor.py
    "$PY" code/historical_counts.py
}
simulations() {
    "$PY" code/engine_checks.py
    for s in calibrate test trade stress; do "$PY" code/simulation.py "$s"; done
    "$PY" code/external.py large 120
    "$PY" code/external.py positive 240
    "$PY" code/highdim.py
}
summarize() {
    "$PY" code/summary.py
    "$PY" code/more.py
}
costs() {
    "$MPY" code/verify_panels.py
    "$MPY" code/paths.py
    "$MPY" code/costs.py
}
case "$MODE" in
    quick) bash code/build.sh; stage_test_data; copy_simulations; replay_market; summarize;;
    sim) bash code/build.sh; simulations; summarize;;
    recalibrate) bash code/build.sh; cp -R "$ROOT"/{hourly,variants} .; copy_simulations; recalibrate; replay_market;;
    cost) cp -R "$ROOT"/{BTC,ETH,base,fits,hourly,variants} .; "$MPY" code/forecast_audit.py; costs;;
    base) fetch_data; initial_test; exit 0;;
    power) "$MPY" code/power_sim.py --out results/power_replay.json; exit 0;;
    audit) cp -R "$ROOT"/{M_extra,S_extra,hourly,fits,bounds} .; "$PY" S_extra/check.py .; "$PY" S_extra/august.py .; "$PY" M_extra/attribute.py .; exit 0;;
    inputs) ln -s "$ROOT/raw" raw; "$PY" code/inputs.py; exit 0;;
    figures)
        cp -R "$ROOT"/figures/scripts figures/
        for asset in BTC ETH; do mkdir "$asset"; cp "$ROOT/$asset/calendar.csv" "$asset/"; done
        cp "$ROOT"/results/{revised_quantiles,BTC_order_rvgap_windows}.csv results/
        "$PY" figures/scripts/sources.py
        for i in 1 2 3 4; do "$PY" "figures/scripts/fig$i.py"; done
        exit 0;;
    market|full)
        bash code/build.sh
        if [[ $MODE == full ]]; then simulations; else copy_simulations; fi
        fetch_data
        if [[ $MODE == full ]]; then initial_test; fi
        "$MPY" code/train.py; "$MPY" code/grid.py
        variants_test; costs; recalibrate; replay_market; summarize
        "$PY" code/compact.py . results/rolling.csv;;
    *) echo "Use verify, inputs, quick, audit, cost, figures, recalibrate, base, power, sim, market or full"; exit 1;;
esac
"$PY" code/checkrun.py "$MODE" "$ROOT"
