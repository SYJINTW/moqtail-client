#!/usr/bin/env bash
# Pin everything a sweep runs into <dir>/bin, so all its runs use the same code even if the source changes meanwhile:
#   bin/{client,origin-edge,relay}   built once from this repo
#   bin/apps/relay/cert/             the relay's certificate (runs start their programs in bin/, as in the repo root)
#   bin/py/{edge,shaper,config,third_party}   (+ data -> testbed/data) the Gaussian selector, scorers, run script, shaper replay, config
#   bin/COMMIT                       the repo's commit, "-dirty" if what a run uses is uncommitted (edge/run_experiment.py --commit)
#   bin/source.patch, bin/untracked.tgz   uncommitted changes and new files, so a dirty build can be rebuilt
# A sweep calls bin/py/edge/run_round.py --bin <dir>/bin; it then starts the pinned Python helpers.
#   testbed/edge/pin_binaries.sh <experiment folder>
set -euo pipefail
export PATH=$HOME/.cargo/bin:${CARGO_HOME:-$HOME/.cargo}/bin:$PATH  # systemd-run units start without the login PATH
T=$(cd "$(dirname "$0")/.." && pwd); R=$(dirname "$T")
D=$(realpath -m "${1:?experiment folder}")/bin
[[ -e $D ]] && { echo "$D exists"; exit 1; }
(cd $R && CXX=g++-12 cargo build --release -q --bin client --bin origin-edge --bin relay)
mkdir -p $D/py $D/apps/relay
cp $R/target/release/{client,origin-edge,relay} $D/
cp -r $R/apps/relay/cert $D/apps/relay/
cp -r $T/edge $T/shaper $T/config $T/third_party $D/py/
ln -s $T/data $D/py/data  # datasets, camera paths, network traces: read in place, never copied
$(python3 $T/config/cfg.py machine.python) $D/py/edge/scheduler.py --help > /dev/null  # the pinned selector imports from its own folder
python3 $T/edge/run_experiment.py --commit > $D/COMMIT
git -C $R diff HEAD > $D/source.patch
git -C $R ls-files -o --exclude-standard -z | tar -C $R --null -T - -czf $D/untracked.tgz
cat $D/COMMIT
