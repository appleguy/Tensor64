#!/bin/sh
# Dependency-light fallback: stream one packed group to stdout.
set -eu

if [ "$#" -ne 2 ]; then
    echo "usage: $0 PACKAGE_DIR train_gNNN|val" >&2
    exit 2
fi

package_dir=$1
group=$2
case "$group" in
    train_g[0-9][0-9][0-9]|val) ;;
    *) echo "invalid group name: $group" >&2; exit 2 ;;
esac

if [ ! -d "$package_dir" ]; then
    echo "package directory does not exist: $package_dir" >&2
    exit 1
fi
xz -dc -- "$package_dir/$group.bin.xz"
